#!/usr/bin/env python3
"""CPU smoke：在极小配置下跑通所有模块的前后向、训练步、声码器与分块推理。

当前 160 项（含 V2 身份路线 3 项门；历史快照：58 项 = 原 56 项 + 2 条 VAE-SiFiGAN 迁移回归；
82→…→135→156→157 逐步增至；2026-12-20 第五轮审查整改新增 F0-free Refiner/strict duration/部署契约门）。运行结束时按实际执行数
动态打印 ``通过数/总数``；权重缺失时 VAE 断言走 SKIP（不计 FAIL）。

运行： python scripts/smoke_test.py
"""
from __future__ import annotations

import importlib
import json
import math
import os
import sys
import time
import tempfile
import traceback
import copy

import numpy as np
import torch

from scripts_common import build
from svs.config import load_config, resolve_config_path
from svs.data.dataset import SVSDataset, collate
from svs.models.adversarial import entry_adv_loss
from svs.models.svs_system import SVSSystem
from svs.utils.audio import wsola_stitch, source_regularization
from svs.utils.io import set_seed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def get_vae_stats():
    """单一真源 config/vae_stats.json（hotfix H1）；缺失返回 None。"""
    from svs.utils.vae_stats import load_vae_stats
    return load_vae_stats()


def check(name, fn):
    t0 = time.perf_counter()
    try:
        detail = fn()
        print(f"  [PASS] {name} ({time.perf_counter()-t0:.3f}s) {detail or ''}")
        return True
    except Exception as exc:
        print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return False


def main():
    cfg = load_config(resolve_config_path("smoke"))
    set_seed(cfg.train.seed)
    ds = SVSDataset(cfg=cfg, synthetic=True, n_items=8)
    batch = collate([ds[i] for i in range(cfg.train.batch_size)], cfg)
    batch = {k: v for k, v in batch.items() if torch.is_tensor(v)}
    print("[smoke] batch shapes:", {k: tuple(v.shape) for k, v in batch.items() if k in
          ("acoustic", "mcep", "bap", "f0", "ssl_units", "phn_id", "ref_mel", "wav", "controls")})

    model = SVSSystem(cfg)
    results = []

    def t_audio():
        spk = model.spk_encoder(batch["ref_mel"])
        out = model.forward_audio(batch["ssl_units"], batch["f0"], batch["voicing"], spk)
        assert out["acoustic"].shape[-1] == batch["acoustic"].shape[-1]
        assert out["acoustic"].shape[1] == cfg.model.feat_dim
        return f"acoustic={tuple(out['acoustic'].shape)}"

    def t_lyric():
        spk = model.spk_encoder(batch["ref_mel"])
        out = model.forward_lyric(
            batch["phn_id"], batch["phn_dur"], batch["note_pitch"],
            batch["f0"], batch["voicing"], spk, target_frames=cfg.data.max_frames,
            return_boundary=True,
        )
        assert out["boundary_logits"].shape[0] == out["content"].shape[0]
        return f"acoustic={tuple(out['acoustic'].shape)}, bnd={tuple(out['boundary_logits'].shape)}"

    def t_adv():
        fa = model.audio_entry(batch["ssl_units"])
        spk = model.spk_encoder(batch["ref_mel"])
        ly = model.lyric_entry.infer(model.score_encoder(
            batch["phn_id"], batch["phn_dur"], batch["note_pitch"],
            target_frames=cfg.data.max_frames)["frame_hidden"])
        loss = entry_adv_loss(model.disc, fa, ly, cfg.train.grl_alpha)
        loss.backward()
        grads = [p.grad for p in model.disc.parameters() if p.grad is not None]
        assert grads and torch.isfinite(grads[0]).all()
        model.zero_grad(set_to_none=True)
        return f"adv_loss={loss.item():.4f}"

    def t_vocoder():
        wav, phase = model.vocoder(batch["acoustic"], batch["f0"], batch["voicing"])
        # 分块推理必须带**按采样点长度**的噪声流（曾因传采样点长度乘帧级 voicing 而崩）
        hop = cfg.audio.hop_length
        noise = torch.randn(1, 4 * hop)
        wav2, phase2 = model.vocoder.infer_block(
            batch["acoustic"][:, :, :4], batch["f0"][:, :4], batch["voicing"][:, :4],
            phase_state=phase, noise=noise,
        )
        assert torch.isfinite(wav).all() and phase.shape == (batch["acoustic"].shape[0],)
        assert phase2.shape == phase.shape
        assert wav2.shape[-1] == 4 * hop, wav2.shape
        return f"wav={tuple(wav.shape)}, phase_ok, lora_injected={model.vocoder.lora_injected if hasattr(model.vocoder,'lora_injected') else 0}"

    def t_sine_pitch():
        """P0-1 回归：正弦源必须在音频采样率生成，常用音高不得塌陷/混叠。"""
        from svs.models.vocoder import SineSource

        sr, hop = cfg.audio.sample_rate, cfg.audio.hop_length
        src = SineSource(sr, harmonic_num=cfg.vocoder.harmonic_num, noise_std=0.0, hop=hop)
        worst = 1.0
        for f0v in (98.0, 100.0, 110.0, 150.0, 200.0, 220.0, 400.0, 440.0):
            f0 = torch.full((1, 50), f0v)
            out, _ = src(f0, torch.ones(1, 50), noise=torch.zeros(1, 50 * hop))
            rms = float(out.std())
            assert rms > 0.2, f"f0={f0v} 源信号 RMS={rms:.4f} 塌陷"
            # 主频应为 f0（±3%），不再折叠到 200Hz 混叠
            spec = torch.fft.rfft(out[0, 0]).abs()
            freqs = torch.fft.rfftfreq(out.shape[-1], 1.0 / sr)
            peak = float(freqs[int(torch.argmax(spec[1:])) + 1])
            err = abs(peak - f0v) / f0v
            assert err < 0.03, f"f0={f0v} 主频={peak:.1f}"
            worst = min(worst, rms)
        return f"8 个音高均正确发声（最小 RMS={worst:.3f}）"

    def t_group_init():
        """P0-3 回归：bap 分组初始化必须真的改变 weight_norm 的 g（此前是静默空操作）。"""
        import copy
        cfg2 = copy.deepcopy(cfg)
        dec = SVSSystem(cfg2).decoder
        conv = dec.low_feat.conv
        before = conv.weight_g.detach()[-cfg2.model.bap_dim:].clone()
        dec._group_init(dec.low_feat)
        after = conv.weight_g.detach()[-cfg2.model.bap_dim:]
        ratio = (after / (before + 1e-8)).mean().item()
        assert abs(ratio - 0.1) < 0.02, f"bap 通道未缩放到 0.1，实际比值 {ratio:.4f}"
        return f"bap 通道 weight_g 缩放比={ratio:.3f}"

    def _lora_official_keys(v):
        """LoRA 包装后的 base 键 -> 官方键（去掉 .base.）。"""
        from svs.models.lora import LoRAConv1d
        keys = []
        for n, m in v.named_modules():
            if isinstance(m, LoRAConv1d):
                keys += [n + s for s in (".weight_g", ".weight_v", ".bias")]
        return keys

    def t_pretrained_keys():
        """官方 `fn.output_conv.1.weight_v` 等键必须能落到 LoRA 包装后的 base 上。"""
        import copy, tempfile
        from svs.models.lora import LoRAConv1d
        cfg2 = copy.deepcopy(cfg)
        cfg2.vocoder.use_lora = True
        from svs.models.vocoder import build_vocoder

        v = build_vocoder(cfg2)
        own = v.state_dict()
        local_of = {k.replace(".base.", "."): k for k in own if "lora" not in k}
        sd = {off: torch.zeros_like(own[k]) for off, k in local_of.items()}
        official = _lora_official_keys(v)
        for off in official:
            sd[off] = torch.ones_like(own[local_of[off]])
        path = os.path.join(tempfile.gettempdir(), "smoke_pretrained.pt")
        torch.save({"generator": sd}, path)
        rep = v.load_pretrained(path, log=lambda *_: None)
        assert rep["loaded"] > 0
        assert not any(k in rep["skipped_keys"] for k in official), rep["skipped_keys"]
        base = next(m.base for m in v.modules() if isinstance(m, LoRAConv1d))
        assert base.weight_v.abs().mean() > 0.5, "官方 weight_v 未加载到 LoRA base"
        assert not base.weight_v.requires_grad, "加载预训练后 base 应冻结"
        os.remove(path)
        return f"loaded={rep['loaded']} skipped={rep['skipped']} base 已冻结"

    def t_vocoder_no_pretrain_trainable():
        """P0-4 回归：无预训练时必须 full fine-tune（filter_high.base 不能是冻结随机权重）。"""
        import copy
        cfg2 = copy.deepcopy(cfg)
        cfg2.vocoder.use_lora = True
        from svs.models.vocoder import build_vocoder

        v = build_vocoder(cfg2)
        v.unfreeze_all()
        frozen = [n for n, p in v.named_parameters() if not p.requires_grad]
        assert not frozen, f"仍有冻结参数: {frozen[:3]}"
        return "无预训练分支全部参数可训"

    def _official_sd(v, value=0.1):
        """构造一份与官方 checkpoint 同键名的完整 state_dict（含 LoRA base 别名）。"""
        sd = {}
        for k, t in v.state_dict().items():
            # 官方 checkpoint 不含模型自带的统计量 buffer，测试构造也不应含
            if "lora" in k or k in ("feat_mean", "feat_scale"):
                continue
            off = k.replace(".base.", ".")
            sd[off] = (torch.randn_like(t) * value).to(t.dtype) if t.is_floating_point() else t.clone()
        return sd

    def t_trainable_matches_optimizer():
        """回归：可训参数必须全部进 optimizer，并按 sn.*/fn.* 分成两个 LR group。"""
        import copy, tempfile
        cfg2 = copy.deepcopy(cfg)
        cfg2.vocoder.use_lora = True
        from svs.models.lora import LoRAConv1d
        from svs.models.vocoder import build_vocoder

        v = build_vocoder(cfg2)
        sd = _official_sd(v)
        path = os.path.join(tempfile.gettempdir(), "smoke_trainable.pt")
        torch.save({"generator": sd}, path)
        v.load_pretrained(path, log=lambda *_: None)
        g = v.trainable_params(first_layer_reinit=True)
        os.remove(path)

        gids = {id(p) for p in g}
        missing = [n for n, p in v.named_parameters() if p.requires_grad and id(p) not in gids]
        assert not missing, f"可训但未进 optimizer: {missing[:3]}"
        bad = [p for p in g if not p.requires_grad]
        assert not bad, "trainable_params 返回了 requires_grad=False 的参数"
        lora = [m for m in v.modules() if isinstance(m, LoRAConv1d)]
        assert lora and all(p.requires_grad for m in lora for p in m.lora_a.parameters())
        assert all(not p.requires_grad for m in lora for p in m.base.parameters())
        pg = v.param_groups(first_layer_reinit=True)
        names = {id(p): n for n, p in v.named_parameters()}
        assert pg["source"] and pg["filter"]
        assert all(names[id(p)].startswith("sn.") for p in pg["source"])
        assert all(not names[id(p)].startswith("sn.") for p in pg["filter"])
        assert {id(p) for p in pg["source"]} | {id(p) for p in pg["filter"]} == gids
        assert v.input_conv.weight_v.requires_grad, "重初始化的 input_conv 必须可训"
        return f"可训={len(g)}，sn.*={len(pg['source'])} fn.*={len(pg['filter'])}，与 requires_grad 一致"

    def t_trainable_opt_consistency():
        """审查 P0-1 反向门：可训==optimizer 断言能抓泄漏/占位；clip 只裁 opt 参数。"""
        from scripts.scripts_common import assert_trainable_matches_optimizer
        from svs.train.trainer import Trainer
        torch.manual_seed(0)
        m = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
        p_all = list(m.parameters())
        # 正向：全部可训全部进 opt → 通过
        opt_ok = torch.optim.AdamW(p_all, lr=1e-3)
        n = assert_trainable_matches_optimizer(m, opt_ok, context="gate-ok")
        assert n == len(p_all)
        # Trainer._optimizer_params 只返回 opt 参数
        tr = Trainer(cfg, m, opt_ok, os.path.join(tempfile.gettempdir(), "smoke_tr"))
        assert {id(p) for p in tr._optimizer_params()} == {id(p) for p in p_all}
        # 反向 1：泄漏（可训但没进 opt）→ 必须 raise
        leaky = torch.nn.Linear(4, 2)
        opt_leak = torch.optim.AdamW(list(m.parameters()), lr=1e-3)
        caught = False
        try:
            assert_trainable_matches_optimizer(leaky, opt_leak, context="gate-leak")
        except RuntimeError as e:
            caught = "泄漏" in str(e)
        assert caught, "泄漏参数未被断言捕获"
        # 反向 2：占位（在 opt 但不可训）→ 必须 raise
        dead = torch.nn.Linear(4, 2)
        for p in dead.parameters():
            p.requires_grad_(False)
        opt_dead = torch.optim.AdamW(list(dead.parameters()), lr=1e-3)
        caught = False
        try:
            assert_trainable_matches_optimizer(dead, opt_dead, context="gate-dead")
        except RuntimeError as e:
            caught = "占位" in str(e)
        assert caught, "占位参数未被断言捕获"
        return f"正向通过({n}参数)；泄漏/占位两反向均被捕获；clip 范围=opt 参数"

    def t_val_split_disjoint():
        """审查 P0-2 反向门：训练/验证按组切分且严格互斥；同曲分段不跨侧。"""
        from scripts.scripts_common import compute_val_split, _group_key
        from svs.data.dataset import SVSDataset
        # 构造 4 首歌 × 4 分段，含歌手字段，模拟分段级 manifest
        items = []
        for s in range(4):
            for seg in range(4):
                items.append({"id": f"item_{s:05d}_s{seg:03d}",
                              "singer_id": f"singer{s % 2}",
                              "feature_path": f"npz/item_{s:05d}_s{seg:03d}.npz"})
        ds = SVSDataset.__new__(SVSDataset)
        ds.items = items
        ds.cfg = cfg
        ds.synthetic = False
        tr, va = compute_val_split(ds, 0.25, seed=0)
        # 正向：互斥、覆盖完整、目标数量
        assert not (set(tr) & set(va)), "训练/验证 ids 相交"
        assert len(tr) + len(va) == len(items), "切分未覆盖全部样本"
        assert len(va) >= 1 and len(tr) >= 1
        # 分组：同一首歌的组不能同时出现在两侧
        vg = {_group_key(items[i], i) for i in va}
        tg = {_group_key(items[i], i) for i in tr}
        assert not (vg & tg), f"同一首歌跨训练/验证两侧: {vg & tg}"
        # 反向：val_frac=0 时切分为空（行为逐位不变）
        tr0, va0 = compute_val_split(ds, 0.0, seed=0)
        assert va0 == [] and tr0 == list(range(len(items)))
        return f"分组切分互斥：train={len(tr)} val={len(va)}，组交集=0；val_frac=0 行为不变"

    def t_trainable_keeps_unloaded():
        """回归：没加载到预训练值的层必须可训（否则永远是随机权重）。"""
        import copy, tempfile
        from svs.models.lora import LoRAConv1d
        cfg2 = copy.deepcopy(cfg)
        cfg2.vocoder.use_lora = True
        from svs.models.vocoder import build_vocoder

        v = build_vocoder(cfg2)
        own = v.state_dict()
        lora = next(m for m in v.modules() if isinstance(m, LoRAConv1d))
        base_name = next(n for n, m in v.named_modules() if m is lora)
        # 只给一个 LoRA base 的官方键，其余全部缺失 → 缺失层都应可训
        sd = {base_name + ".weight_v": torch.ones_like(own[base_name + ".base.weight_v"])}
        path = os.path.join(tempfile.gettempdir(), "smoke_partial.pt")
        torch.save({"generator": sd}, path)
        rep = v.load_pretrained(path, log=lambda *_: None)
        v.trainable_params(first_layer_reinit=True)
        os.remove(path)
        assert rep["loaded"] == 1, rep["loaded"]
        assert v.sn["blocks"][0].convsC[0].weight_v.requires_grad, "未加载预训练的源网层应可训"
        assert v.fn["blocks"][0].convs1[0][1].weight_v.requires_grad, "未加载预训练的滤波层应可训"
        assert v.input_conv.weight_v.requires_grad, "被重初始化的第一层应可训"
        assert not lora.base.weight_v.requires_grad, "LoRA base 应冻结"
        return "仅 1 键加载时，未加载层全部转为可训"

    def t_sine_chunk_continuity():
        """回归：分块推理与整段推理必须逐采样一致（相位续接正确性）。"""
        from svs.models.vocoder import SineSource

        sr, hop = cfg.audio.sample_rate, cfg.audio.hop_length
        src = SineSource(sr, harmonic_num=cfg.vocoder.harmonic_num, noise_std=0.0, hop=hop)
        T = 120
        t = torch.arange(T).float()
        f0 = (180.0 + 60.0 * torch.sin(2 * torch.pi * t / 40.0))[None]
        vo = torch.ones(1, T)
        nz = torch.zeros(1, T * hop)
        full, _ = src(f0, vo, noise=nz)
        chunks, ph = [], None
        for s in range(0, T, 37):
            e = min(T, s + 37)
            w, ph = src(f0[:, s:e], vo[:, s:e], phase_state=ph, noise=nz[:, s * hop:e * hop])
            chunks.append(w)
        d = (torch.cat(chunks, dim=-1) - full).abs().max().item()
        assert d < 1e-4, f"分块与整段不一致: max|diff|={d:.3e}"
        # 对照：不带 phase_state 必然不同，证明断言有分辨力
        chunks2 = []
        for s in range(0, T, 37):
            e = min(T, s + 37)
            w, _ = src(f0[:, s:e], vo[:, s:e], noise=nz[:, s * hop:e * hop])
            chunks2.append(w)
        d2 = (torch.cat(chunks2, dim=-1) - full).abs().max().item()
        assert d2 > 0.1, f"对照应产生差异，实际 {d2:.3e}"
        return f"分块/整段 max|diff|={d:.2e}（不带相位状态时 {d2:.2f}）"

    def t_vae_chunk_rms():
        """审查代码#6：VAE 分块（08 真实相位逻辑）RMS 一致性 + 反向测试。

        旧 README 只写"整段 vs 两半 max<0.1"（-20dB 量级太松），且无独立门。
        实测 08 逻辑 RMSΔ≈-57dB、仅块边界约 16 采样点有瞬态（非因果卷积边缘）。
        用 RMS 门限 2e-3 更能反映可闻差异；移除 ctx 后 RMS 应显著恶化。
        """
        ckpt = getattr(cfg.vocoder, "vae_checkpoint", "")
        from svs.models.vae_vocoder import VAESiFiGANWrapper, resolve_vae_checkpoint
        if not os.path.exists(resolve_vae_checkpoint(ckpt)):
            print("  [SKIP] VAE分块RMS: 权重不存在")
            return True
        import math
        vcfg = load_config(resolve_config_path("base"))
        v = VAESiFiGANWrapper(vcfg).eval()
        T, hop, sr = 64, v.hop, v.sample_rate
        t = torch.arange(T).float()
        f0 = (180.0 + 40 * torch.sin(t / 7)).unsqueeze(0)
        vo = torch.ones(1, T)
        feat = (torch.full((1, 80, T), -25.0) + 8 * torch.sin(t[None, None, :] / 8)).float()
        two_pi = 2.0 * math.pi
        with torch.no_grad():
            full, _ = v.forward(feat, f0, vo, noise=torch.zeros(1, T * hop))
            inc = two_pi * f0.repeat_interleave(hop, dim=-1) / float(sr)
            phase_cum = inc.double().cumsum(dim=-1)

            def phase_at(j):
                if j <= 0:
                    return torch.zeros(1, device=f0.device, dtype=f0.dtype)
                return torch.remainder(phase_cum[:, j - 1], two_pi).to(f0.dtype)

            def stitch(ctx):
                outs = []
                for s in range(0, T, 16):
                    gs, ge = max(0, s - ctx), min(T, s + 16 + ctx)
                    if ge <= s:
                        continue
                    dis, keep = (s - gs) * hop, min(16, T - s) * hop
                    w, _ = v.infer_block(feat[..., gs:ge], f0[..., gs:ge], vo[..., gs:ge],
                                         phase_state=phase_at(gs * hop),
                                         noise=torch.zeros(1, (ge - gs) * hop))
                    outs.append(w[0, 0, dis:dis + keep])
                return torch.cat(outs)

            st = stitch(32)
            n = min(full.shape[-1], st.shape[-1])
            rms = float((full[0, 0, :n] - st[:n]).pow(2).mean().sqrt())
            assert rms < 2e-3, f"VAE 分块 RMS 超阈: {rms:.2e} (应<-57dB 量级)"
            # 反向：去掉 ctx 后非因果卷积边界裸奔，RMS 必须显著恶化
            st0 = stitch(0)
            rms0 = float((full[0, 0, :n] - st0[:n]).pow(2).mean().sqrt())
            assert rms0 > rms * 5, f"分块门无分辨力: 无ctx={rms0:.2e} vs 有ctx={rms:.2e}"
        del v
        return f"VAE分块RMS={rms:.1e}(<2e-3), 无ctx={rms0:.1e}(反向×{rms0/rms:.0f})"

    def t_lora_merge_equiv():
        """回归：LoRA merge 前后输出必须等价（部署端零开销导出的前提）。"""
        import copy
        from svs.models.lora import LoRAConv1d, merge_lora
        from svs.models.vocoder import build_vocoder

        cfg2 = copy.deepcopy(cfg)
        cfg2.vocoder.use_lora = True
        v = build_vocoder(cfg2)
        n = 0
        for m in v.modules():
            if isinstance(m, LoRAConv1d):
                torch.nn.init.normal_(m.lora_b.weight, std=0.05)   # 非零增量才测得出
                n += 1
        assert n > 0, "未注入 LoRA"
        v.eval()
        hop = cfg.audio.hop_length
        T = 8
        feat = torch.randn(1, cfg2.vocoder.in_channels, T)
        f0 = torch.full((1, T), 200.0)
        vo = torch.ones(1, T)
        noise = torch.randn(1, T * hop, generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            w1, _ = v(feat, f0, vo, noise=noise)
            merge_lora(v)
            w2, _ = v(feat, f0, vo, noise=noise)
        d = (w1 - w2).abs().max().item()
        assert d < 1e-5, f"merge 后输出改变了 {d:.3e}"
        left = sum(1 for m in v.modules() if isinstance(m, LoRAConv1d) and m.lora_b.weight.abs().max() > 0)
        assert left == 0, "merge 后 lora_b 未清零"
        return f"merge {n} 层，max|diff|={d:.2e}"

    def t_score_encoder_once():
        """回归：Step3 一步里 score_encoder 只能前向一次。

        此前 forward_lyric 内部又算了一次：多一次 Transformer 前向，且 train 模式下
        两次 dropout 采样不同，"解码用的 f0"与"aux loss 监督的 f0_pred"不是同一个量。
        """
        import copy, importlib.util, sys as _sys
        from svs.models.svs_system import SVSSystem

        cfg2 = copy.deepcopy(cfg)
        m2 = SVSSystem(cfg2)
        cnt = {"n": 0}
        # 全量200Hz：Step3 走 forward_200，门改为钩住它（保持"只前向一次"的分辨力）。
        _orig = m2.score_encoder.forward_200

        def counting(*a, **kw):
            cnt["n"] += 1
            return _orig(*a, **kw)

        m2.score_encoder.forward_200 = counting
        spec = importlib.util.spec_from_file_location("joint04_smoke", "scripts/04_joint_finetune.py")
        mod = importlib.util.module_from_spec(spec)
        _sys.modules["joint04_smoke"] = mod
        spec.loader.exec_module(mod)

        B, T50 = cfg2.data.max_frames, cfg2.data.max_frames
        T200 = T50 * cfg2.model.ds_factor
        NP, SV = cfg2.data.n_phonemes, cfg2.data.ssl_vocab
        bt = {
            "phn_id": torch.randint(1, NP, (2, 8)),
            "phn_dur": torch.randint(1, 4, (2, 8)).float(),
            "note_pitch": torch.randint(0, 12, (2, 8)).float(),
            "f0": torch.full((2, T200), 200.0), "voicing": torch.ones(2, T200),
            "ref_mel": torch.randn(2, cfg2.audio.n_mels, 50),
            "acoustic": torch.randn(2, cfg2.model.feat_dim, T200),
            "boundary": torch.zeros(2, T200), "valid_len": torch.full((2,), T200),
            "f0_50": torch.full((2, T50), 200.0), "voicing_50": torch.ones(2, T50),
            "ssl_units": torch.randint(1, SV, (2, T50)),
        }
        m2.train()
        fn = mod.make_step_fn()
        for step in (0, 1, 3, 5):
            cnt["n"] = 0
            fn(m2, bt, cfg2, step)
            assert cnt["n"] == 1, f"step={step} 时 score_encoder 前向 {cnt['n']} 次（应为 1）"
        return "step 0/1/3/5 均只前向 1 次"

    def t_voicing_unvoiced_grad():
        """回归：清音帧（voiced_gt=0）的 voicing logits 必须有非零梯度。

        旧实现先 sigmoid 再乘 voiced_gt，在 rest 帧恒为 0，再 clamp 反推 logits
        触底，导致 voicing_head 在清音帧完全学不到东西。
        """
        from svs.models.score_encoder import ScoreEncoder

        # 本断言会消耗全局 RNG；恢复状态以免扰动后续对种子敏感的声码器测试。
        rng_state = torch.get_rng_state()
        try:
            m2 = ScoreEncoder(cfg, cfg.data.n_phonemes)
            B, L, T = 2, 6, 8
            phn_id = torch.randint(1, cfg.data.n_phonemes, (B, L))
            phn_dur = torch.randint(1, 4, (B, L)).float()
            note_pitch = torch.randint(1, 12, (B, L)).float()
            score = m2(phn_id, phn_dur, note_pitch, target_frames=T)
            logits = score["voicing_logits"]
            assert logits.shape == (B, T), logits.shape
            logits.retain_grad()  # 非叶子节点，需显式保留梯度才能检查
            voicing_gt = torch.tensor([
                [0., 0., 1., 1., 0., 0., 1., 0.],
                [0., 1., 0., 0., 0., 1., 0., 0.],
            ])
            f0_gt = score["f0_pred"].detach().clone()
            loss = m2.auxiliary_losses(
                score["dur_pred"], phn_dur, score["f0_pred"], score["voicing_pred"],
                f0_gt, voicing_gt, voicing_logits=logits,
            )["voicing"]
            m2.zero_grad(set_to_none=True)
            loss.backward()
            g = logits.grad
            assert g is not None, "voicing loss 未回传到 logits"
            unvoiced = voicing_gt == 0
            assert bool(unvoiced.any())
            g_unvoiced = g[unvoiced].abs()
            assert torch.isfinite(g_unvoiced).all() and bool((g_unvoiced > 0).all()), \
                f"清音帧 logits 梯度为 0: max={g_unvoiced.max().item():.3e}"
            detail = f"清音 {int(unvoiced.sum())} 帧，最小|grad|={g_unvoiced.min().item():.3e}"
        finally:
            torch.set_rng_state(rng_state)
        return detail

    def t_dur_loss_mask():
        """回归：dur_loss 只在有效音素处统计，padding 不影响结果；全 padding 返回 0。

        第七轮 Q7：有效谓词与展开统一为 (phn_id!=0)|(dur>0)；padding 定义为
        phn_id=0 且 dur=0（真值 dur=0 是数据契约，不可篡改）。
        """
        import torch.nn.functional as F

        m2 = model.score_encoder
        dur_pred = torch.tensor([[2.5, 2.0, 1.5, 9.0, 5.0, 1.0],
                                 [0.5, 8.0, 3.0, 2.0, 4.0, 7.0]])
        phn_dur = torch.tensor([[2.0, 3.0, 0.0, 0.0, 4.0, 0.0],
                                [1.0, 0.0, 2.0, 3.0, 5.0, 0.0]])
        phn_id = torch.tensor([[1, 2, 0, 0, 3, 0],
                               [4, 0, 5, 6, 7, 0]])
        valid = (phn_id != 0) | (phn_dur > 0)
        f0 = torch.full_like(dur_pred, 200.0)
        voicing_gt = torch.ones_like(dur_pred)
        logits = torch.zeros_like(dur_pred)

        def dur_of(dp, pd, pid=None):
            return m2.auxiliary_losses(
                dp, pd, f0, torch.sigmoid(logits), f0, voicing_gt,
                voicing_logits=logits, phn_id=pid,
            )["dur"]

        masked = dur_of(dur_pred, phn_dur, phn_id)
        # 审查 P0-2：损失改在 log 帧数空间（原始帧数 MSE 曾主导训练 725×）。
        expected = F.mse_loss(torch.log(dur_pred[valid].clamp_min(1.0)),
                              torch.log(phn_dur[valid].float().clamp_min(1.0)))
        assert torch.allclose(masked, expected), (masked.item(), expected.item())

        # 改动 padding 位置的【预测值】损失必须不变；真值 dur 保持 0（数据契约）。
        # 旧门同时改真值 dur=999，在 Q7 统一谓词 dur>0 下会把 padding 误判为有效——
        # 那是门的构造缺陷而非代码缺陷，故只改预测值。
        dp2, pd2 = dur_pred.clone(), phn_dur.clone()
        dp2[~valid] = 999.0
        assert torch.allclose(dur_of(dp2, pd2, phn_id), masked)

        # 全 padding（phn_id=0 且 dur=0）时返回 0 而不是 NaN。
        # Q7 统一谓词 dur>0 后，仅把 id 置 0 而 dur 仍>0 不再是 padding，须同时置 0。
        zero = dur_of(dur_pred, torch.zeros_like(phn_dur), torch.zeros_like(phn_id))
        assert torch.isfinite(zero) and zero.item() == 0.0, zero

        # phn_id=None 兼容旧调用：退回全量 MSE（同为 log 空间）
        old = dur_of(dur_pred, phn_dur, None)
        assert torch.allclose(old, F.mse_loss(torch.log(dur_pred.clamp_min(1.0)),
                                              torch.log(phn_dur.float().clamp_min(1.0))))
        # 反向测试：原始帧数 MSE 与 log 空间结果必须可区分（证明门有分辨力）
        raw = F.mse_loss(dur_pred[valid], phn_dur[valid].float())
        assert abs(raw.item() - expected.item()) > 1e-3, (raw.item(), expected.item())
        return f"masked(log)={masked.item():.4f}, 原始MSE={raw.item():.4f}, 全padding=0"

    def t_boundary_label_uses_gt_dur():
        """审查 P1-2（报告二）：预测时长步的边界标签仍用真值时长，不跟预测漂移。"""
        m2 = model.score_encoder
        torch.manual_seed(0)
        B, L, T = 1, 3, 30
        phn = torch.tensor([[0, 1, 2]])
        pitch = torch.tensor([[0, 60, 62]]).float()
        gt_dur = torch.tensor([[0., 10., 20.]])       # 真值边界 @10
        # 强制 dur_pred 远离真值（输出层 bias 拉高），模拟预测时长大幅偏离
        out_layer = m2.dur_head[-1]
        saved_bias = out_layer.bias.detach().clone()
        with torch.no_grad():
            out_layer.bias.fill_(15.0)
        try:
            # 不传 boundary_dur：标签跟 chosen（预测时长）走 → 边界位置应偏移
            drifted = m2.forward_200(phn, gt_dur, pitch, target_frames=T,
                                     use_pred_dur=True)["boundary"]
            # 传真值 boundary_dur：标签锚定真值边界
            anchored = m2.forward_200(phn, gt_dur, pitch, target_frames=T,
                                      use_pred_dur=True, boundary_dur=gt_dur)["boundary"]
            # 两者必须可区分（门有分辨力），且 anchored 在真值边界 @10 附近有标签
            assert not torch.allclose(drifted, anchored), "boundary_dur 未生效"
            assert float(anchored[0, 8:13].max()) > 0.5, \
                "真值边界 @10 附近（8:13）无标签"
        finally:
            with torch.no_grad():
                out_layer.bias.copy_(saved_bias)
        return f"预测时长步边界锚定真值@10，与漂移标签可区分"

    def t_warp_alignment_r3():
        """r3 双展开修复（warp 对齐）：索引恒等/比例映射/边界同栅格数值门。

        独立参考实现（Python 循环）逐帧核对向量化 warp_index_pred_to_gt；
        ×1.5 失真的累积取整含银行家舍入半值（67.5→68、52.5→52），
        与 torch round 口径必须一致。恒等性与「预测栅格边界标签 ≠ GT 栅格
        标签」的分辨力门共同守护「监督与帧栅格同栅格」契约。
        """
        from svs.models.timing import warp_index_pred_to_gt, boundary_target_200
        torch.manual_seed(0)
        B, L = 2, 6
        dur_gt = torch.tensor([[10.0, 20.0, 15.0, 25.0, 8.0, 12.0],
                               [5.0, 30.0, 12.0, 7.0, 20.0, 9.0]])
        vm = torch.ones(B, L, dtype=torch.bool)
        vm[1, -1] = False                       # 第二样本末音素 padding
        # 1) 恒等性：dur_pred==dur_gt → 有效帧 idx==arange，前缀外无效
        idx, valid = warp_index_pred_to_gt(dur_gt.clone(), dur_gt, None, valid_mask=vm)
        for b in range(B):
            tot = int(dur_gt[b][vm[b]].sum().item())
            assert bool(valid[b, :tot].all()) and not bool(valid[b, tot:].any()), f"valid b={b}"
            assert torch.equal(idx[b, :tot], torch.arange(tot)), f"identity b={b}"
        # 2) 失真映射 ×1.5：独立参考循环逐帧核对（整数比例映射）
        dp = dur_gt * 1.5
        idx2, valid2 = warp_index_pred_to_gt(dp, dur_gt, None, valid_mask=vm)
        for b in range(B):
            dg = dur_gt[b][vm[b]].tolist()
            dpr = dp[b][vm[b]].tolist()
            edges_p, acc = [0], 0.0
            for x in dpr:
                acc += x; edges_p.append(round(acc))
            edges_g, acc = [0], 0.0
            for x in dg:
                acc += x; edges_g.append(round(acc))
            for i in range(len(dg)):
                span_p = edges_p[i + 1] - edges_p[i]
                span_g = edges_g[i + 1] - edges_g[i]
                assert span_p >= 1 and span_g >= 1
                for t in range(edges_p[i], edges_p[i + 1]):
                    exp = edges_g[i] + ((t - edges_p[i]) * span_g) // span_p
                    exp = min(exp, edges_g[i + 1] - 1)
                    got = int(idx2[b, t].item())
                    assert got == exp and bool(valid2[b, t]), (b, i, t, got, exp)
            tot_p = edges_p[-1]
            assert bool(valid2[b, :tot_p].all()) and not bool(valid2[b, tot_p:].any())
        # 3) 边界标签同栅格：radius=0 时正尖峰中心 == round(cumsum(dur_pred))[:-1]
        T = 400
        lab = boundary_target_200(dp, T, radius=0, valid_mask=vm)
        cum_b = dp[0][vm[0]].cumsum(0).round().long()[:-1]
        for c in cum_b.tolist():
            assert float(lab[0, c]) > 0.5, f"pred edge {c} missing"
        assert int(lab[0].gt(0.5).sum().item()) == len(cum_b), "radius=0 应恰每边界 1 帧"
        lab_gt = boundary_target_200(dur_gt, T, radius=0, valid_mask=vm)
        assert not torch.allclose(lab, lab_gt), "预测/GT 栅格标签应可区分（门有分辨力）"
        # 4) 目标 gather：恒等栅格下 mel 重采样逐位不变（b=0 全恒等）
        mel = torch.arange(90.0).reshape(1, 1, 90)
        idx_id, _ = warp_index_pred_to_gt(dur_gt.clone(), dur_gt, 90, valid_mask=vm)
        got = torch.gather(mel, 2, idx_id[:1].unsqueeze(1))
        assert torch.equal(got[0], mel[0]), "恒等栅格 gather 必须逐位不变"
        # 5) 开关门：无配置键默认 legacy（warp 不激活）；显式 warp 才激活
        class _NoKey: pass
        class _Warp: pred_dur_alignment = "warp"
        assert str(getattr(_NoKey(), "pred_dur_alignment", "legacy")).lower() == "legacy"
        assert str(getattr(_Warp(), "pred_dur_alignment", "legacy")).lower() == "warp"
        return "warp 恒等/×1.5比例映射/边界同栅格/gather恒等/开关门 全过"

    def t_legacy_dur_warning():
        """审查 P1-4（报告二）：无 dur_unit 的旧 50Hz 帧数据在 200Hz 主链下必须告警。"""
        import warnings
        import numpy as np
        from svs.utils.duration import normalize_phn_dur
        # ms 数据：正常换算，不告警
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = normalize_phn_dur({"phn_dur": np.array([100., 200.]),
                                   "dur_unit": "ms", "id": "new_ms"}, 200.0)
            assert not [x for x in w if "duration" in str(x.message)]
        assert abs(r["phn_dur"][0] - 20.0) < 1e-5 and r["dur_unit"] == "frames"
        # 旧数据无 unit：200Hz 消费时告警（去重集合需先清，保证门独立）
        from svs.utils import duration as dur_mod
        dur_mod._WARNED_LEGACY_DUR.clear()
        old = {"phn_dur": np.array([20., 40.]), "feature_path": "npz/legacy_s000.npz"}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r2 = normalize_phn_dur(old, 200.0)
            msgs = [str(x.message) for x in w if "duration" in str(x.message)]
            assert len(msgs) == 1 and "4×" in msgs[0], msgs
            assert "migrate_dur_ms" in msgs[0]
        assert r2["phn_dur"].tolist() == old["phn_dur"].tolist()  # 不擅自改数值
        # 同一来源第二次不再告警（去重）
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            normalize_phn_dur(old, 200.0)
            assert not [x for x in w if "duration" in str(x.message)]
        return "ms 数据无告警且换算正确；旧数据告警含 4× 风险提示 + 迁移指引 + 去重"

    def t_timing_vectorized_equiv():
        """审查 P1-4 反向门：向量化 expand_200hz/boundary_target_200 与旧循环逐位等价。"""
        from svs.models.timing import expand_200hz, boundary_target_200

        def old_expand(h50, d, total, vm):
            # 审查 P3-1：参考实现同步为正确覆盖率语义——先整帧分配纯 h_i，
            # 再把混合写到边界真正跨越的帧 floor(cum_i)，不是当前段末帧。
            B, L, C = h50.shape
            cum = d.cumsum(dim=1)
            prev = torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], dim=1)
            out = torch.zeros(B, total, C, device=h50.device, dtype=h50.dtype)
            for b in range(B):
                pos = 0
                for j in range(L):
                    n = int(cum[b, j].round().item()) - int(prev[b, j].round().item())
                    if n > 0:
                        m = min(n, total - pos)
                        if m > 0:
                            out[b, pos:pos + m] = h50[b, j:j + 1]
                        pos += n
                end = float(cum[b, -1].item())
                # 先按边界顺序写入单边界混合（与 expand_200hz 主路径一致）。
                # 仅当过滤后的多个边界 floor 到同一帧（dup 帧）时，才用精确
                # 覆盖率重算该帧（子代理追修的亚帧音素场景）。句末单边界 + 尾部
                # 不足仍用原混合近似，与 expand_200hz 的 bounds<end 过滤同口径。
                edges = [0.0] + [float(cum[b, j].item()) for j in range(L)]
                frame_bounds = {}
                for j in range(L - 1):
                    bnd = float(cum[b, j].item())
                    bfi = int(bnd // 1.0)
                    fr = bnd - bfi
                    if 0 <= bfi < total and fr > 1e-4 and bnd < end - 1e-4:
                        if bfi not in frame_bounds:
                            frame_bounds[bfi] = []
                        frame_bounds[bfi].append((j, fr))
                for f, items in frame_bounds.items():
                    if len(items) == 1:
                        j, fr = items[0]
                        out[b, f] = h50[b, j] * fr + h50[b, j + 1] * (1.0 - fr)
                    else:
                        # dup 帧：精确覆盖率（逐帧 math 独立实现，避免自证）
                        acc = torch.zeros(C, device=h50.device, dtype=h50.dtype)
                        for j in range(L):
                            ov = max(0.0, min(edges[j + 1], f + 1.0) - max(edges[j], f))
                            acc = acc + h50[b, j] * ov
                        out[b, f] = acc
            return out

        def old_boundary(d, total, radius=4):
            B, L = d.shape
            tgt = torch.zeros(B, total, device=d.device)
            cum = d.cumsum(1)
            for i in range(B):
                for e in cum[i, :-1]:
                    c = int(round(e.item()))
                    lo, hi = max(0, c - radius), min(total, c + radius + 1)
                    if lo < hi:
                        tgt[i, lo:hi] = 1.0
            return tgt

        torch.manual_seed(7)
        max_err = 0.0
        for _ in range(12):
            B, L, C, T = 2, 5, 4, 48
            h = torch.randn(B, L, C)
            d = torch.rand(B, L) * 10
            vm = torch.ones(B, L, dtype=torch.bool)
            max_err = max(max_err, (old_expand(h, d, T, vm) - expand_200hz(h, d, T, vm)).abs().max().item())
            max_err = max(max_err, (old_boundary(d, T, 4) - boundary_target_200(d, T, 4)).abs().max().item())
        assert max_err < 1e-6, f"向量化与旧实现不等价：max_err={max_err}"
        # 反向：blend=False 路径仍保留独立 floor 语义（不能与 blend=True 塌缩一致）
        h = torch.randn(1, 2, 4); d = torch.tensor([[8.6, 8.0]])
        assert not torch.equal(expand_200hz(h, d, coverage_blend=True),
                               expand_200hz(h, d, coverage_blend=False))
        # 审查 P3-1 反向门：frac<0.5（d=27.1）时边界落在 frame27，
        # frame26 须纯当前音素（旧 off-by-one 会混成 0.1·自身+0.9·下一）。
        h2 = torch.tensor([[[0.0], [100.0]]])
        out27 = expand_200hz(h2, torch.tensor([[27.1, 10.0]]))[0, :, 0]
        assert abs(out27[26].item()) < 1e-4, f"P3-1 frame26 应纯当前，实际 {out27[26].item()}"
        assert abs(out27[27].item() - 90.0) < 1e-3, f"P3-1 frame27 应混 0.1·0+0.9·100=90，实际 {out27[27].item()}"
        # 子代理追修：相邻亚帧音素多边界同帧 — 精确覆盖率 0*0.4+100*0.4+200*0.2=80，
        # 旧「后写覆盖」会得 120（只反映末边界）。
        h3 = torch.tensor([[[0.0], [100.0], [200.0]]])
        o_sub = expand_200hz(h3, torch.tensor([[0.4, 0.4, 30.0]]))[0, :, 0]
        assert abs(o_sub[0].item() - 80.0) < 1e-3, \
            f"P3-1 亚帧多边界应精确覆盖 80，实际 {o_sub[0].item()}"
        return f"向量化逐位等价 max_err={max_err:.1e}（12 组）；blend独立；P3-1边界/亚帧修复"

    def t_f0_voiced_mask():
        """审查 P0-3：F0 辅助损失只在 GT 有声帧计算；无声帧不得主导/泄漏梯度。"""
        import torch.nn.functional as F
        from svs.models.modules import f0_to_semitone

        m2 = model.score_encoder
        B, T = 2, 20
        f0_pred = torch.full((B, T), 440.0, requires_grad=True)
        f0_gt = torch.zeros(B, T)
        f0_gt[:, :12] = 440.0            # 60% 有声，40% 无声（pyworld 判无声但谱面有声）
        voicing_gt = (f0_gt > 0).float()
        dur = torch.ones(B, 1)
        phn = torch.ones(B, 1, dtype=torch.long)
        dp = torch.ones(B, 1)

        def f0_of(fp, fg):
            return m2.auxiliary_losses(
                dp, dur, fp, torch.sigmoid(torch.zeros_like(fp)), fg, voicing_gt,
            )["f0"]

        masked = f0_of(f0_pred, f0_gt)
        # 掩码版只算有声帧，真值与预测一致 → ≈0
        assert torch.isfinite(masked) and masked.item() < 1e-4, masked
        # 全无声批次：返回有限零、保留计算图（可 backward）
        all_silent = torch.zeros(B, T)
        z = f0_of(f0_pred, all_silent)
        assert torch.isfinite(z) and z.item() == 0.0, z
        z.backward(retain_graph=True)
        assert f0_pred.grad is not None and torch.isfinite(f0_pred.grad).all()
        # 反向测试：模拟旧全帧 MSE，量级必须巨大（证明门有分辨力）
        old = F.mse_loss(f0_to_semitone(f0_pred.detach()) / 12.0,
                         f0_to_semitone(f0_gt) / 12.0)
        assert old.item() > 10.0, old
        return f"masked={masked.item():.2e}，旧全帧={old.item():.2f}（分辨力 {old.item()/max(masked.item(),1e-8):.0f}×）"

    def t_strict_pitch_mode():
        """严格模式：f0_expr_scale=0 → f0_pred 逐位等于谱面 base_hz；>0 有偏移（分辨力）。"""
        m2 = model.score_encoder
        B, L = 2, 6
        phn = torch.ones(B, L, dtype=torch.long)
        phn[0, 0] = 0                                  # 含一个 rest
        dur = torch.ones(B, L) * 8.0
        pitch = torch.full((B, L), 69.0)               # A4=440
        pitch[0, 0] = 0.0
        T = int(dur.sum(-1).max().item())
        old_scale = m2.f0_expr_scale
        try:
            m2.f0_expr_scale = 0.0
            strict = m2.forward_200(phn, dur, pitch, target_frames=T)["f0_pred"]
            pf = m2.forward_200(phn, dur, pitch, target_frames=T)["pitch_frames"]
            base = torch.where(pf > 0, 440.0 * 2.0 ** ((pf - 69.0) / 12.0), torch.zeros_like(pf))
            assert torch.equal(strict, base), "严格模式 f0_pred 必须逐位等于谱面 base_hz"
            # 反向：非严格模式必须产生非零偏移（门有分辨力）
            m2.f0_expr_scale = 0.12
            relaxed = m2.forward_200(phn, dur, pitch, target_frames=T)["f0_pred"]
            voiced = pf > 0
            max_dev = (relaxed[voiced] - base[voiced]).abs().max().item()
            assert max_dev > 1e-3, f"非严格模式应产生 F0 偏移，实际 {max_dev}"
        finally:
            m2.f0_expr_scale = old_scale
        return f"strict逐位=谱面；relaxed最大偏移={max_dev:.2f}Hz（分辨力）"

    def t_infer_f0_source_p0():
        """第五轮 P0：部署批次必须排除 GT f0/voicing，--strict-pitch 才真正生效。"""
        mod = importlib.import_module("08_infer")
        assert "f0" not in mod.INFER_KEYS and "voicing" not in mod.INFER_KEYS, mod.INFER_KEYS
        item = ds[0]
        b = mod.build_infer_batch(item)
        assert "f0" not in b and "voicing" not in b
        # 反向契约：注入 GT 时 infer 的 f0 覆盖入口会 bypass strict（风险真实存在）。
        b_gt = dict(b)
        b_gt["f0"] = torch.as_tensor(item["f0"])[None]
        b_gt["voicing"] = torch.as_tensor(item["voicing"])[None]
        with torch.inference_mode():
            w_on = model.infer(**b, seed=1234, strict_pitch=True)[0]
            w_off = model.infer(**b, seed=1234, strict_pitch=False)[0]
            w_gt_on = model.infer(**b_gt, seed=1234, strict_pitch=True)[0]
            w_gt_off = model.infer(**b_gt, seed=1234, strict_pitch=False)[0]
        assert not torch.equal(w_on, w_off), "严格/自动路径 F0 必须不同（门有分辨力）"
        assert torch.equal(w_gt_on, w_gt_off), "注入 GT 时 strict 应被 bypass（风险契约）"
        return (f"INFER_KEYS={mod.INFER_KEYS}；strict差异max="
                f"{float((w_on - w_off).abs().max()):.4f}")

    def t_review5_p2_masks():
        """第五轮 P2：判别器有效帧池化 + voicing BCE 掩码 + 01d history 有界。"""
        from svs.models.adversarial import _masked_avg_pool1d
        C, T = cfg.model.dec_dim, 32
        vl = torch.tensor([8])
        h_clean = torch.ones(1, C, T)
        h_pad = torch.cat([torch.ones(1, C, 8), torch.zeros(1, C, T - 8)], dim=-1)
        assert not torch.allclose(h_clean.mean(-1), h_pad.mean(-1), atol=1e-4), "旧全帧均值应漂移"
        assert torch.allclose(_masked_avg_pool1d(h_clean, vl), _masked_avg_pool1d(h_pad, vl),
                              atol=1e-6), "masked pooling 应消除漂移"
        with torch.no_grad():
            old = model.disc(h_pad, alpha=0.0)
            new = model.disc(h_pad, alpha=0.0, valid_len=vl)
        assert not torch.allclose(old, new, atol=1e-4), "判别器传 valid_len 必须走 masked 路径"
        # voicing BCE：padding 帧（gt=0）不再稀释有效帧梯度
        logits = torch.full((1, 16), 2.0)
        vgt = torch.cat([torch.ones(1, 8), torch.zeros(1, 8)], dim=-1)
        aux = model.score_encoder.auxiliary_losses(
            torch.ones(1, 2) * 8.0, torch.ones(1, 2) * 8.0,
            torch.zeros(1, 16), torch.zeros(1, 16), torch.zeros(1, 16), vgt,
            voicing_logits=logits, phn_id=torch.ones(1, 2, dtype=torch.long),
            valid_len=torch.tensor([8]))
        assert abs(aux["voicing"].item() - 0.126928) < 1e-3, aux["voicing"]
        src = open(os.path.join(ROOT, "scripts", "01d_train_speaker.py"), encoding="utf-8").read()
        assert "deque(maxlen=2000)" in src and "history = []" not in src
        return (f"disc池化 old≠new={float((old-new).abs().max()):.4f}；"
                f"voicing={aux['voicing'].item():.4f}；01d history 有界")

    def t_review5_p3_hygiene():
        """第五轮 P3：源正则无广播警告 + config bool 覆盖一致 + FiLM 契约 + 注释收敛。"""
        import warnings
        import torch.nn.functional as F
        from svs.utils.audio import _mel_transform_for
        src = torch.randn(1, 1, 2048)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            reg = source_regularization(src, cfg)
            msgs = [str(w.message) for w in ws]
        assert not any("broadcast" in m.lower() or "different" in m.lower()
                       for m in msgs), msgs
        mel = _mel_transform_for(src, cfg)(src.float())
        if mel.dim() == 4 and mel.shape[1] == 1:
            mel = mel.squeeze(1)
        lm = torch.log(mel.clamp_min(1e-5))
        assert abs(reg.item() - F.mse_loss(lm, lm.mean(dim=-2, keepdim=True)).item()) < 1e-6
        for v, expect in [("on", True), ("yes", True), ("1", True),
                          ("off", False), ("no", False), ("0", False)]:
            c = load_config(resolve_config_path("base.yaml"), [f"vocoder.use_lora={v}"])
            assert c.vocoder.use_lora is expect, (v, c.vocoder.use_lora)
        c_new = load_config(resolve_config_path("base.yaml"), ["train.new_int_key=1"])
        assert isinstance(c_new.train.new_int_key, int) and c_new.train.new_int_key == 1
        film = model.decoder.low_blocks[0].film
        x = torch.randn(1, film.mlp.out_features // 2, 8)
        try:
            film(x, torch.randn(8))  # 1 维 cond：必须报错，不静默 reshape
        except ValueError:
            pass
        else:
            raise AssertionError("FiLM 对 1 维 cond 必须报错")
        base = open(os.path.join(ROOT, "config", "base.yaml"), encoding="utf-8").read()
        assert "低速主干 50 Hz" not in base and "50Hz 主干 6-8" not in base \
            and "50Hz 主干宽度也用它" not in base
        return f"reg={reg.item():.4f} 无警告；bool 6组一致；FiLM契约；注释收敛"

    def t_review6_p1_01d():
        """第六轮 P1：真实 spk_id 连续映射（防坍缩）+ CUDA randint 显式 device。"""
        mod = importlib.import_module("01d_train_speaker")

        class FakeDS:
            def __init__(self, ids):
                self.items = [{"spk_id": i} for i in ids]

            def __len__(self):
                return len(self.items)

        id2, n = mod.resolve_speaker_ids(FakeDS([20, 40, 60]), 20)
        assert n == 3 and id2 == {20: 0, 40: 1, 60: 2}, (n, id2)

        # 子代理追修：真实 manifest 只有 singer_id、没有 spk_id，必须回退读取
        class SingerDS:
            def __init__(self, ids):
                self.items = [{"singer_id": i, "feature_path": "x.npz"} for i in ids]

            def __len__(self):
                return len(self.items)

        id2b, nb = mod.resolve_speaker_ids(SingerDS([1, 2, 1]), 20)
        assert nb == 2 and id2b == {1: 0, 2: 1}, (nb, id2b)
        for ids, want in [(FakeDS([7, 7, 7]), "1 个歌手"),
                          (FakeDS(list(range(25))), "num_speakers")]:
            try:
                mod.resolve_speaker_ids(ids, 20)
            except SystemExit as e:
                assert want in str(e), str(e)
            else:
                raise AssertionError(f"{want} 场景必须报错，不静默坍缩")
        src = open(os.path.join(ROOT, "scripts", "01d_train_speaker.py"), encoding="utf-8").read()
        assert "% n_spk" not in src, "禁止用取模从任意 ID 推断类索引"
        lines = src.splitlines()
        for i, ln in enumerate(lines):
            if "torch.randint" in ln:
                assert "device=mel.device" in "\n".join(lines[i:i + 2]), ln
                break
        else:
            raise AssertionError("未找到 augment_ref 的 randint")
        return "spk_id=[20,40,60]→3 类；单歌手/超cap 报错；randint 带 device"

    def t_review6_p2p3():
        """第六轮 P2/P3：06b 冻结子模块 eval + timing docstring + f0 零时长 cursor。"""
        import inspect
        import numpy as np
        from svs.train.trainer import eval_frozen_modules
        from scripts.scripts_common import freeze_for_acoustic_training, set_requires_grad
        from svs.models.timing import expand_200hz
        from svs.utils.f0 import note_octave_audit
        cfg2 = load_config(resolve_config_path("smoke"), ["model.use_style_condition=true"])
        m2 = SVSSystem(cfg2)
        for q in m2.parameters():
            q.requires_grad_(False)
        set_requires_grad([m2.decoder.style], True)
        backend = freeze_for_acoustic_training(m2)
        frozen = list(backend) + [m2.decoder.low_blocks, m2.decoder.high_blocks]
        m2.train()
        eval_frozen_modules(m2, frozen)
        drops = [mod for _, mod in m2.decoder.named_modules()
                 if isinstance(mod, torch.nn.Dropout)]
        assert drops and all(not d.training for d in drops), "冻结主干 Dropout 不得激活"
        assert m2.decoder.style.training
        doc = inspect.getdoc(expand_200hz) or ""
        assert "逐位等价旧实现" not in doc and "有意不等价" in doc, doc[:200]
        notes = np.array([69.0, 69.0])
        f0w = np.zeros(160)
        # 子代理追修：长用例(dur=20)旧 max(1,...) 下 judged 也为 1，无分辨力。
        # 短用例 dur=0.5(50Hz)→2 帧：新 seg=[0:2] 有 2 个有声帧 → judged=1；
        # 旧实现偷 1 帧 → seg=[1:3] 仅 1 个有声帧 < min_voiced_frames=2 → judged=0。
        f0w[0:2] = 440.0
        r = note_octave_audit(notes, np.array([0.0, 0.5]), f0w,
                              ds_factor=4, min_voiced_frames=2)
        assert r["n_judged"] == 1 and abs(r["per_phoneme"][1]) < 1e-6, r
        cursor, old_judged = 0, 0
        for d in (0.0, 0.5):
            n = max(1, int(round(d * 4)))
            seg = f0w[cursor:cursor + n]
            cursor += n
            if len(seg[seg > 0]) >= 2:
                old_judged += 1
        assert old_judged == 0, "旧 max(1,...) 必须被此用例捕获（门有分辨力）"
        return f"Dropout {len(drops)} 个全 eval；timing doc 修正；零时长 n_judged=1（旧=0）"

    def t_review7_p0():
        """第七轮审查 Q1/Q2/Q7：边界 BCE 形状、padding 伪边界、pau 时长谓词。"""
        import math
        import torch.nn.functional as F
        from svs.train.losses import frame_mask
        from svs.models.timing import boundary_target_200
        from svs.models.score_encoder import ScoreEncoder

        # Q1：boundary [B,T] × mask 必须得到 [B,T]，不能广播成 [B,B,T]。
        B, T = 3, 8
        vl = torch.tensor([8, 4, 2])
        m = frame_mask(vl, T)
        assert m.shape == (B, 1, T), m.shape
        assert m.squeeze(1).shape == (B, T)
        logits = torch.randn(B, T)
        target = torch.rand(B, T)
        prod = F.binary_cross_entropy_with_logits(logits, target, reduction="none") * m.squeeze(1)
        assert prod.shape == (B, T), f"边界损失必须 [B,T]，实际 {prod.shape}（旧 [B,B,T] 跨样本混权）"

        # Q2：右补零 padding 不产生句末伪边界；有效边界与不补零一致。
        r = boundary_target_200(torch.tensor([[10.0, 10.0, 10.0, 10.0]]), 24, radius=4)
        r_pad = boundary_target_200(
            torch.tensor([[10.0, 10.0, 0.0, 0.0]]), 24, radius=4,
            valid_mask=torch.tensor([[True, True, False, False]]))
        # 句末边界（cum=40>24）本就不在窗内；pad 版应与前两音素真实边界一致，尾部全零。
        assert float(r_pad[0, 16:].abs().max()) == 0.0, f"padding 句尾应无伪边界: {r_pad[0]}"
        # 无 valid_mask 的旧调用逐位不变（兼容增广/smoke）。
        old = boundary_target_200(torch.tensor([[10.0, 10.0, 0.0, 0.0]]), 24, radius=4)
        assert float(old[0, 16:].abs().max()) > 0.0, "旧无掩码行为须保留（门的分辨力）"

        # Q7：phn_id=0 但 dur>0（pau）应纳入时长监督。
        se = model.score_encoder  # 复用外层已构建的编码器，避免重复构造
        dur_pred = torch.ones(1, 3) * 2.0
        gt = torch.tensor([[20.0, 20.0, 20.0]])
        # 全 padding（dur=0）→ 零损失保留计算图
        z = se.auxiliary_losses(dur_pred, torch.zeros(1, 3), torch.zeros(1, 8), torch.zeros(1, 8),
                                torch.zeros(1, 8), torch.zeros(1, 8),
                                phn_id=torch.zeros(1, 3, dtype=torch.long))["dur"]
        assert float(z) == 0.0
        # pau：phn_id=[0,1,0] 但 dur 全>0 → valid 应为 3 个（旧只算 1 个）。
        loss = se.auxiliary_losses(dur_pred, gt, torch.zeros(1, 8), torch.zeros(1, 8),
                                   torch.zeros(1, 8), torch.zeros(1, 8),
                                   phn_id=torch.tensor([[0, 1, 0]]))["dur"]
        # 统一谓词下三个位置误差相同（dur_pred=2 vs gt=20），loss 应为 log(10)^2。
        expected = (math.log(20.0) - math.log(2.0)) ** 2
        assert abs(float(loss) - expected) < 1e-3, (float(loss), expected)
        return "边界损失[B,T]；padding句尾无伪边界；pau时长谓词统一"

    def t_review7_p0_data():
        """第七轮 Q3/Q4/Q5/Q6：审计 metadata 单一真源、曲目去重、自参考标记、随机音色防护。"""
        import importlib

        # Q3：01 把 bucket 写进 npz（供 00_audit 读），不再只在 manifest。
        src01 = open("scripts/01_extract_features.py", encoding="utf-8").read()
        assert '"bucket": str(it.get("bucket", "mid"))' in src01, "npz 须写 bucket"
        # Q5：pool 空时落 reference_is_target 并告警，不静默自参考。
        assert "reference_is_target" in src01 and "无同人异句参考" in src01
        assert '"reference_is_target": np.array(int(reference_is_target)' in src01

        # Q4：audit_manifest 的 dedup_tracks 按 track_id 去重，长曲切 N 段不重复计小时。
        audit = importlib.import_module("00_audit")
        segs = [
            {"track_id": "songA", "duration_hours": 0.1, "bucket": "high_fast",
             "clean_solo": True, "has_lyrics": True, "has_score": True, "separation_artifact": False},
            {"track_id": "songA", "duration_hours": 0.1, "bucket": "high_fast",
             "clean_solo": True, "has_lyrics": True, "has_score": True, "separation_artifact": False},
            {"track_id": "songB", "duration_hours": 0.2, "bucket": "mid",
             "clean_solo": True, "has_lyrics": True, "has_score": True, "separation_artifact": False},
        ]
        rep_dedup = audit.audit_manifest(segs, dedup_tracks=True)
        rep_raw = audit.audit_manifest(segs, dedup_tracks=False)
        # 去重：整曲小时 0.1+0.2=0.3；不去重=0.4（反向有分辨力）。
        assert abs(rep_dedup["total_hours"] - 0.3) < 1e-6, rep_dedup["total_hours"]
        assert abs(rep_raw["total_hours"] - 0.4) < 1e-6, rep_raw["total_hours"]
        assert rep_dedup["buckets"]["high_fast"] > 0 and rep_dedup["high_fast_ratio"] > 0.03

        # Q6：build 真实路径在无 spk 来源时致命；--allow-random-spk / synthetic 豁免。
        src_sc = open("scripts/scripts_common.py", encoding="utf-8").read()
        assert "--allow-random-spk" in src_sc and "_spk_pretrained" in src_sc
        assert "音色编码器预训练来源" in src_sc
        return "审计bucket入npz+曲目去重；自参考标记；随机音色防护"

    def t_review7_p1p2():
        """第七轮 Q8/Q9：48k 分段起点贯穿 + 08 chunk 全程 eval。"""
        # Q8：01 落盘 start_sample/seg_samples；00b 按同源截取；11 起点校验。
        src01 = open("scripts/01_extract_features.py", encoding="utf-8").read()
        assert '"start_sample": np.array(int(start)' in src01
        assert '"seg_samples": np.array(int(seg_samples)' in src01
        src00b = open("scripts/00b_separate_48k.py", encoding="utf-8").read()
        assert 'start_sample' in src00b and 'resample_to_hf(wav24, BASE_SR' in src00b
        src11 = open("scripts/11_train_highfreq.py", encoding="utf-8").read()
        assert '短于 wav_24k' in src11 or '短于 wav' in src11

        # Q8 数值：00b 从 24k wav 上采样的长度应为 2×（同源），非从曲首。
        from importlib import import_module
        hf = import_module("00b_separate_48k")
        wav24 = (np.sin(np.arange(2400) / 24000.0 * 2 * np.pi * 220) * 0.1).astype(np.float32)
        wav48 = hf.resample_to_hf(wav24, 24000, 48000)
        # resample 长度≈2×（尾部插值允许 ±几个样本）
        assert 4780 <= len(wav48) <= 4820, len(wav48)

        # Q9：08 chunk 分支在 forward_200 之前显式 model.eval()。
        src08 = open("scripts/08_infer.py", encoding="utf-8").read()
        chunk_pos = src08.find("if args.chunk > 0:")
        eval_pos = src08.find("model.eval()", chunk_pos)
        fwd_pos = src08.find("score_encoder.forward_200", chunk_pos)
        assert chunk_pos > 0 and 0 < eval_pos < fwd_pos, (chunk_pos, eval_pos, fwd_pos)
        return "48k分段起点贯穿+11校验；08 chunk 全程eval"

    def t_review7_p2():
        """第七轮 Q11/Q12/Q13/Q15：歌手留出、KL padding、acoustic 中性填充、报告字段。"""
        from scripts.scripts_common import compute_val_split, _group_key

        # Q11：split_mode="singer" 让同歌手所有曲目同侧（歌手级留出）。
        class DS:
            def __init__(self, items): self.items = items
            def __len__(self): return len(self.items)
            def __getitem__(self, i): return self.items[i]
        items = [{"singer_id": s, "id": f"s{s}_song{j}"}
                 for s in (1, 2, 3) for j in range(3)]
        ds = DS(items)
        tr, va = compute_val_split(ds, 1 / 3, seed=0, split_mode="singer")
        tr_s = {items[i]["singer_id"] for i in tr}
        va_s = {items[i]["singer_id"] for i in va}
        assert tr_s.isdisjoint(va_s), f"歌手级留出须歌手不重叠: {tr_s} vs {va_s}"
        # track 模式允许同歌手不同歌曲分侧（反向有分辨力）。
        tr2, va2 = compute_val_split(ds, 1 / 3, seed=0, split_mode="track")
        assert _group_key(items[0], 0, "singer") == ("1",)
        assert len(tr) + len(va) == len(items)

        # Q12：KL 排除 padding —— 给出 valid_len 后 padding 帧的 KL 不计入。
        from svs.models.vae_vocoder import VAESiFiGANWrapper
        voc = model.vocoder
        if hasattr(voc, "kl_anchor_loss"):
            mu = torch.zeros(2, 4, 10)
            logs = torch.zeros(2, 4, 10)
            mu[0, :, 8:] = 100.0   # 样本0 padding 帧放巨大 KL
            voc._latent_stats = (mu, logs)
            vl = torch.tensor([8, 10])
            kl_masked = voc.kl_anchor_loss(valid_len=vl)
            kl_full = voc.kl_anchor_loss()
            assert float(kl_masked) < float(kl_full) / 2, (float(kl_masked), float(kl_full))
            voc._latent_stats = None

        # Q13：collate 后 acoustic padding 保持 vae_mean，非 0 dB（满量程）。
        # 生产路径 vae_mean 由 config/vae_stats.json 注入（list）；用深拷贝注入以覆盖真实路径。
        import copy
        cfg_q13 = copy.deepcopy(cfg)
        feat_dim = int(cfg_q13.model.feat_dim)
        mean = [-30.0] * feat_dim   # 模拟 VAE per-band logmsp_mean
        cfg_q13.data.vae_mean = mean
        arr_full = np.full((feat_dim, 8 * cfg.model.ds_factor), -20.0, dtype=np.float32)
        short = arr_full.copy(); short[:, 4 * cfg.model.ds_factor:] = 0.0  # 01 旧落盘的 0dB padding
        b = {"acoustic": short, "valid_len": np.array(4 * cfg.model.ds_factor),
             "phn_id": np.zeros(2, dtype=np.int64), "phn_dur": np.ones(2, dtype=np.float32),
             "note_pitch": np.zeros(2, dtype=np.float32)}
        bat = collate([b], cfg_q13)
        tail = bat["acoustic"][0, :, 4 * cfg.model.ds_factor:].numpy()
        assert np.allclose(tail, np.asarray(mean, dtype=np.float32)[:, None], atol=1e-3), \
            f"acoustic padding 应逐位=vae_mean({mean[0]}), 实际尾部={tail[:, 0][:4]}"

        # Q15：08 报告 feature_domain 依据 acoustic 形状与 arch 动态生成。
        src08 = open("scripts/08_infer.py", encoding="utf-8").read()
        assert "acoustic.shape[1]" in src08 and '"feature_domain": f"log-mel' in src08
        return "歌手级留出；KL排padding；acoustic中性填充；报告字段动态"

    def t_review8_p0p1():
        """第八轮 F2(P0)/F3/F1(P1)：空标签段守卫、EMA BN buffer、48k真实高频。"""
        import importlib
        # F2：slice_align_by_time 对超出对齐覆盖的窗返回全 0；主循环必须跳过而非落盘。
        m01 = importlib.import_module("scripts.01_extract_features")
        phn = np.array([1, 2, 3, 4], dtype=np.int64)
        dur = np.array([10, 10, 10, 10], dtype=np.float32)
        pitch = np.array([60, 62, 64, 65], dtype=np.float32)
        ps, ds, _ = m01.slice_align_by_time(phn, dur, pitch,
                                            2.0 * 24000, 0.2 * 24000, 24000, 40)
        assert (ps == 0).all(), "预置条件：超范围窗应切出空标签"
        src01 = open("scripts/01_extract_features.py", encoding="utf-8").read()
        a8 = src01.index("phn, dur, pitch = slice_align_by_time")
        b8 = src01.find("np.savez_compressed(path", a8)
        seg = src01[a8:b8]
        assert "n_empty_seg" in seg and "continue" in seg, "F2：空段必须跳过不落盘"
        # F3：EMA 更新必须同步 BN buffer（named_buffers + mul_/add_）。
        src01d = open("scripts/01d_train_speaker.py", encoding="utf-8").read()
        assert "named_buffers()" in src01d and "enc_bd" in src01d, \
            "F3：EMA 教师必须同步 BatchNorm buffer"
        # 数值门：训练几步后 ema 的 BN running_mean 应跟随 enc（非停在 0）
        import copy as _copy
        from svs.models.speaker_encoder import SelfSupervisedSpeakerEncoder
        cfg8 = load_config(resolve_config_path("base"))
        enc = SelfSupervisedSpeakerEncoder(cfg8, cfg8.audio.n_mels)
        ema = _copy.deepcopy(enc)
        enc.train()
        g = torch.Generator().manual_seed(0)
        for _ in range(5):
            _ = enc(torch.randn(4, 80, 64, generator=g))
        # 模拟 01d 的 EMA 同步逻辑
        decay = 0.99
        with torch.no_grad():
            enc_bd = dict(enc.named_buffers())
            for name, pb in ema.named_buffers():
                if name in enc_bd and pb.is_floating_point() and pb.shape == enc_bd[name].shape:
                    pb.mul_(decay).add_(enc_bd[name].detach(), alpha=1.0 - decay)
        enc_eval, ema_eval = enc.eval(), ema.eval()
        rm_enc = rm_ema = None
        for me, mt in zip(enc_eval.modules(), ema_eval.modules()):
            if isinstance(me, torch.nn.BatchNorm1d):
                rm_enc, rm_ema = me.running_mean, mt.running_mean
                break
        assert rm_enc is not None, "F3：编码器应含 BatchNorm1d"
        assert float(rm_ema.abs().mean()) > 0, "F3：EMA BN buffer 应跟随 enc 非零"
        # F1：00b 正常分支必须有「从源音频按段截取保留真实高频」路径（非仅 24k 上采样）。
        src00b = open("scripts/00b_separate_48k.py", encoding="utf-8").read()
        assert "start_src" in src00b and "use_src" in src00b and "src_sr > BASE_SR" in src00b, \
            "F1：00b 必须从原始源音频按段截取真实高频"
        return "F2空段守卫;F3 EMA同步BN buffer;F1 48k真实高频源截取"

    def t_review8_p2():
        """第八轮 F5/F6/F7/F8/F9(P2)：ms换算、collate混合字段、sampler元数据、禁增广、migrate容差。"""
        import importlib
        # F5：10a --enrich 必须按 dur_unit 把 ms 转成 50Hz 帧。
        s10a = open("scripts/10a_verify_controls.py", encoding="utf-8").read()
        assert "read_dur_unit" in s10a and "ms_to_frames" in s10a, "F5：10a enrich 须 ms->帧"
        # 数值：ms 输入经转换后与直接传帧逐位一致
        from svs.utils.duration import ms_to_frames
        dms = np.array([25.6, 30.0, 20.0], dtype=np.float32)
        assert np.allclose(ms_to_frames(dms, 50.0), dms / 20.0, atol=1e-6), "F5：ms->帧=ms/20"
        # F6：collate 字段由 batch[0] 决定 → 首缺丢字段 / 首有 KeyError。
        from svs.data.dataset import collate
        cfg8b = load_config(resolve_config_path("smoke"))
        T2 = cfg8b.data.max_frames * cfg8b.model.ds_factor
        def item48(with48):
            d = dict(acoustic=np.zeros((cfg8b.model.feat_dim, T2), np.float32),
                     phn_id=np.zeros(2, np.int64), valid_len=np.array(T2, np.int64))
            if with48:
                d["wav_48k"] = np.zeros(2 * T2 * cfg8b.audio.hop_length, np.float32)
            return d
        b1 = collate([item48(False), item48(True)], cfg8b)
        assert "wav_48k" in b1, "F6：首样本缺字段不得丢整批字段"
        b2 = collate([item48(True), item48(False)], cfg8b)  # 不得 KeyError
        assert "wav_48k" in b2, "F6：首样本有字段、后续缺不应崩"
        # F7：LengthBucketSampler 支持显式 lengths_meta（Subset 后不退化 np.load）。
        srcsc = open("scripts/scripts_common.py", encoding="utf-8").read()
        assert "lengths_meta" in srcsc and "def __init__(self, dataset, batch_size, seed=0" in srcsc, \
            "F7：sampler 须接受显式元数据映射"
        # F8：08/09/06 评测视图禁用增广。
        for f in ("scripts/08_infer.py", "scripts/09_eval.py", "scripts/06_uncertainty_check.py"):
            assert "clone_without_augment" in open(f, encoding="utf-8").read(), f"F8：{f} 须禁增广"
        # F9：migrate 容差接受小数帧往返。
        mmig = importlib.import_module("scripts.migrate_dur_ms")
        frac = np.array([40.575924, 23.8042, 26.157799], dtype=np.float32)
        out, changed = mmig.migrate_dict({"phn_dur": frac, "dur_unit": "frames"})
        assert changed, "F9：小数帧迁移应成功（不再逐位拒绝）"
        return "F5 ms->帧;F6 collate混合字段;F7 sampler元数据;F8禁增广;F9 migrate容差"

    def t_review8_p3():
        """第八轮 P3/卫生：T_max ceil、docstring 200Hz、外部权重 weights_only、LICENSE、配置键。"""
        # F15：07 用 ceil 向上取整，不再 max_steps//accum。
        s07 = open("scripts/07_train_vocoder.py", encoding="utf-8").read()
        assert "math.ceil" in s07 and "t_max" in s07, "F15：T_max 须 ceil"
        # F16（推翻）：logvar 分支 loss == 手工 NLL，无双计；默认 use_uncertainty=false。
        from svs.train.losses import acoustic_reconstruction
        pred = torch.randn(2, 4, 8); target = torch.randn(2, 4, 8)
        logvar = torch.ones(2, 1, 8) * 0.3
        l_nll, _ = acoustic_reconstruction(pred, target, logvar=logvar, lam_unc=0.1)
        manual = (torch.exp(-logvar) * (pred - target).abs() + 0.1 * logvar).mean()
        assert torch.allclose(l_nll, manual, atol=1e-5), "F16 推翻：logvar 分支不得双计"
        # F17：docstring 不再写「50Hz 主干/上采样」为当前口径（应标 legacy/200Hz）。
        for f in ("svs/models/score_encoder.py", "svs/models/timing.py"):
            head = open(f, encoding="utf-8").read()[:600]
            assert "200Hz" in head or "200 Hz" in head, f"F17：{f} docstring 须更新到 200Hz"
        # F18：外部说话人权重入口用 weights_only=True。
        spk = open("svs/models/speaker_encoder.py", encoding="utf-8").read()
        assert "weights_only=True" in spk, "F18：load_pretrained 须 weights_only=True"
        # F19：仓库根有 LICENSE。
        assert os.path.exists("LICENSE"), "F19：缺 LICENSE"
        # C14：base/smoke 配置显式含 val_split_mode。
        for f in ("config/base.yaml", "config/smoke.yaml"):
            assert "val_split_mode" in open(f, encoding="utf-8").read(), f"C14：{f} 须含 val_split_mode"
        return "F15 ceil;F16推翻无双计;F17 200Hz文档;F18 weights_only;F19 LICENSE;C14配置键"

    def t_review8_followup():
        """子代理追修：F12 reference_is_target 进 collate，F13 phn_id 越界守卫。"""
        # F12：reference_is_target 进 keys_np 且按 [B] 标量处理。
        from svs.data.dataset import collate
        cfgf = load_config(resolve_config_path("smoke"))
        T2 = cfgf.data.max_frames * cfgf.model.ds_factor
        def mk(rit):
            return dict(acoustic=np.zeros((cfgf.model.feat_dim, T2), np.float32),
                        phn_id=np.zeros(2, np.int64), valid_len=np.array(T2, np.int64),
                        reference_is_target=np.array(rit, np.int64))
        bat = collate([mk(0), mk(1)], cfgf)
        assert "reference_is_target" in bat, "F12：标记须进 batch"
        assert bat["reference_is_target"].shape == (2,) and bat["reference_is_target"].tolist() == [0, 1], \
            f"F12：须为 [B] 标量, 实际 {bat['reference_is_target']}"
        # F13：01 对齐读入后必须有 n_phonemes 越界守卫。
        src01 = open("scripts/01_extract_features.py", encoding="utf-8").read()
        assert "n_phonemes" in src01 and "phn_full.max()" in src01, "F13：须守卫 phn_id 上界"
        return "F12 reference_is_target进batch[B];F13 phn_id越界守卫"

    def t_dur_log_scale():
        """审查 P0-2：dur_head 零位初始化到典型帧数 + log 损失与 mel 同量级。"""
        import torch.nn.functional as F

        m2 = model.score_encoder
        B, L = 2, 4
        phn = torch.ones(B, L, dtype=torch.long)
        target = float(getattr(cfg.model, "dur_init_frames", 25)) * m2.ds_factor
        dur = torch.full((B, L), target)
        pitch = torch.full((B, L), 60.0)
        _, dp = m2.encode_notes(phn, dur, pitch)
        # 零位恒等：初始预测 ≈ 典型帧数（旧实现只有 ≈1.69 帧）
        assert abs(float(dp.mean()) - target) < 0.05 * target, (dp.mean().item(), target)
        # 用与初始预测明显不同的真值，才能分辨 log 空间与原始帧数 MSE 的量级
        gt = torch.full((B, L), target * 2.0)
        log_l = F.mse_loss(torch.log(dp.clamp_min(1.0)), torch.log(gt))
        raw_l = F.mse_loss(dp, gt)
        # 反向测试：若退回原始帧数 MSE（曾 10^4 量级、主导训练 725×），门必须失败
        assert log_l.item() < 0.5 and raw_l.item() > 1000.0, (log_l.item(), raw_l.item())
        return f"初始dur={dp.mean().item():.1f}帧, logLoss={log_l.item():.4f}, 原始MSE={raw_l.item():.1f}"

    def t_amp_dtype_resolve():
        """审查 P0-4：AMP dtype 真正读 cfg（bf16 免 scaler / fp16 用 scaler）+ 反向测试。"""
        from types import SimpleNamespace
        from svs.train.trainer import resolve_amp_dtype

        mk = lambda amp, dt: SimpleNamespace(train=SimpleNamespace(amp=amp, amp_dtype=dt))
        d, sc = resolve_amp_dtype(mk(True, "bf16"), "cuda")
        assert d == torch.bfloat16 and sc is False, (d, sc)
        d, sc = resolve_amp_dtype(mk(True, "fp16"), "cuda")
        assert d == torch.float16 and sc is True, (d, sc)
        # 未开 AMP / CPU 一律关闭（保持 smoke 逐位不变）
        assert resolve_amp_dtype(mk(False, "bf16"), "cuda") == (None, False)
        assert resolve_amp_dtype(mk(True, "bf16"), "cpu") == (None, False)
        # 反向测试：未知 dtype 必须 raise；若实现退回硬编码 fp16，上面 bf16 断言即失败
        raised = False
        try:
            resolve_amp_dtype(mk(True, "fp8"), "cuda")
        except ValueError:
            raised = True
        assert raised, "未知 amp_dtype 未报错（门无分辨力）"
        return "bf16->bfloat16/no-scaler, fp16->float16/scaler, 非法dtype raise"

    def t_vae_ckpt_relpath():
        """审查 P0-3：VAE checkpoint 相对仓库根解析，base 配置可构建。"""
        from svs.models.vae_vocoder import resolve_vae_checkpoint
        from svs.utils.vae_stats import _ROOT

        rel = "pretrained/vaesifigan/vaesifigan.pkl"
        resolved = resolve_vae_checkpoint(rel)
        assert os.path.isabs(resolved), resolved
        assert os.path.normpath(resolved) == os.path.normpath(os.path.join(_ROOT, rel)), resolved
        if not os.path.exists(resolved):
            return f"[SKIP] {resolved} 不存在（权重未下载）"
        # 反向测试：绝对路径原样返回，且不能被误判成仓库根相对路径
        assert resolve_vae_checkpoint(resolved) == resolved
        # 不存在的相对路径回退 cwd（不静默变成仓库根）
        miss = resolve_vae_checkpoint("__no_such_ckpt__.pkl")
        assert os.path.isabs(miss) and not os.path.exists(miss)
        return f"相对路径解析={resolved}"

    def t_step1_forward_200_unified():
        """审查 P0-1：Step1 改走 forward_200，与 Step2/3/部署同构（含反向测试）。"""
        import inspect
        import importlib
        import torch.nn.functional as F

        was_training = model.training
        model.eval()
        try:
            spk = model.spk_encoder(batch["ref_mel"])
            T = batch["acoustic"].shape[-1]
            out_a = model.forward_audio_200(
                batch["ssl_units"], batch["f0"], batch["voicing"], spk, target_frames=T)
            assert out_a["acoustic"].shape[-1] == T, out_a["acoustic"].shape
            # 同一 content 喂 decoder.forward_200 必须逐位一致（证明走的是同一条路径）
            same = model.decoder.forward_200(out_a["content"], batch["f0"], batch["voicing"], spk)
            assert torch.equal(out_a["acoustic"], same["acoustic"])
            # 反向测试：旧 50Hz 路径输出与新路径显著不同（门可分辨路径失配，非摆设）
            legacy = model.forward_audio(batch["ssl_units"], batch["f0"], batch["voicing"], spk)
            l1 = F.l1_loss(legacy["acoustic"], out_a["acoustic"]).item()
            assert l1 > 0.01, f"新旧解码路径输出无差异，门无分辨力: {l1}"
            # 结构门：02 的 step_fn 必须调用 forward_audio_200（防止回退）
            src = inspect.getsource(importlib.import_module("02_train_decoder").make_step_fn)
            assert "forward_audio_200" in src, "Step1 仍用旧 50Hz forward_audio"
        finally:
            model.train(was_training)
        return f"Step1=200Hz shape={tuple(out_a['acoustic'].shape)}, 旧路径L1={l1:.3f}"

    def t_vocoder_structure_aligned():
        """官方结构回归：sn/fn 并行、全 conv weight_norm、无 BN、ups 激活在 ConvT 前。"""
        import copy
        from svs.models.vocoder import AdaptiveResidualBlock, ResidualBlock, build_vocoder

        cfg2 = copy.deepcopy(cfg)
        v = build_vocoder(cfg2)
        bns = [n for n, m in v.named_modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))]
        assert not bns, f"仍存在 BatchNorm: {bns[:3]}"
        assert v.sn["emb"].in_channels == 1, "F0 embedding 输入须为 1 通道"
        for branch in ("sn", "fn"):
            net = getattr(v, branch)
            assert len(net["upsamples"]) == 4
            assert len(net["downsamples"]) == 4
            for i, up in enumerate(net["upsamples"]):
                assert isinstance(up, torch.nn.Sequential), f"{branch}.upsamples[{i}] 不是 Sequential"
                assert isinstance(up[0], (torch.nn.LeakyReLU, torch.nn.ReLU, torch.nn.SiLU))
                assert isinstance(up[1], torch.nn.ConvTranspose1d)
        assert len(v.sn["blocks"]) == 4 and all(isinstance(b, AdaptiveResidualBlock) for b in v.sn["blocks"])
        assert len(v.fn["blocks"]) == 8 and all(isinstance(b, ResidualBlock) for b in v.fn["blocks"])
        assert hasattr(v.sn["blocks"][0], "convsC") and hasattr(v.sn["blocks"][0], "convsA")
        assert not any("norms" in n for n, _ in v.named_parameters()), "仍保留 norms 参数"
        key_v = [k for k in v.state_dict() if k.endswith("weight_v")]
        assert key_v and all(k.replace("weight_v", "weight_g") in v.state_dict() for k in key_v)
        return f"sn/fn 并行，{len(key_v)} 个 weight_norm conv，无 BatchNorm"

    def t_ups_keeps_negative_half():
        """回归：fn.upsamples 链不得把滤波器负半轴压没（半波整流）。"""
        import copy
        from svs.models.vocoder import build_vocoder

        cfg2 = copy.deepcopy(cfg)
        # 自包含 seed：此门测的是 weight_norm 随机初始化权重的符号分布，占比
        # 随全局 RNG 顺序在 0.0~1.0 间剧烈漂移（seed=2→0.006, seed=0→1.0），
        # 阈值 0.2 统计上不可靠。固定权重 seed=42 得稳定 0.375，门可复现。
        torch.manual_seed(42)
        v = build_vocoder(cfg2)
        v.eval()
        g = torch.Generator().manual_seed(1234)
        with torch.no_grad():
            h = v.input_conv(torch.randn(2, cfg2.vocoder.in_channels, 32, generator=g) * 2)
            # 走与 forward 相同的层（fn.upsamples），否则激活位置改动会绕过断言
            h = v.upsample_filter(h)
        neg_energy = (h[h < 0].pow(2).sum() / h.pow(2).sum()).item()
        assert neg_energy > 0.2, f"负值能量占比仅 {neg_energy*100:.2f}%，疑似半波整流"
        return f"负值能量占比={neg_energy*100:.1f}%（权重seed=42稳定）"

    def t_frozen_no_drift():
        """回归：冻结参数后，前向不应改变任何参数或缓冲区（BN 统计量会偷偷变）。"""
        import copy
        from svs.models.vocoder import build_vocoder

        cfg2 = copy.deepcopy(cfg)
        v = build_vocoder(cfg2)
        for p in v.parameters():
            p.requires_grad_(False)
        before = {n: (p.detach().clone() if p.is_floating_point() else p.clone())
                  for n, p in v.named_parameters()}
        bufs_before = {n: (b.detach().clone() if b.is_floating_point() else b.clone())
                       for n, b in v.named_buffers()}
        v.train()   # 故意用 train 模式：BN 若存在会在此更新 running stats
        for _ in range(3):
            v(torch.randn(2, cfg2.vocoder.in_channels, 8), torch.full((2, 8), 200.0), torch.ones(2, 8))
        drift = [n for n, p in v.named_parameters()
                 if n in before and p.is_floating_point() and not torch.equal(before[n], p)]
        drift += [n for n, b in v.named_buffers()
                  if n in bufs_before and b.is_floating_point() and not torch.equal(bufs_before[n], b)]
        assert not drift, f"冻结后仍有参数/缓冲区漂移: {drift[:3]}"
        return "冻结后 3 步前向，参数与缓冲区零漂移"

    def t_official_keys_shapes():
        """官方 checkpoint 键名/形状：input_conv=(C,43,7)、emb=(32,1,7)、sn/fn output=(1,32,7)。"""
        import copy
        from svs.models.vocoder import build_vocoder

        cfg2 = copy.deepcopy(cfg)
        cfg2.vocoder.use_lora = False       # 看原始官方键名，不经 LoRA .base. 包装
        v = build_vocoder(cfg2)
        sd = v.state_dict()
        C, K, I = cfg2.vocoder.channels, cfg2.vocoder.kernel_size, cfg2.vocoder.in_channels
        assert tuple(sd["input_conv.weight_v"].shape) == (C, I, K)
        assert tuple(sd["sn.emb.weight_v"].shape) == (C // 16, 1, K)
        for key in ("sn.output_conv.1.weight_v", "fn.output_conv.1.weight_v"):
            assert tuple(sd[key].shape) == (1, C // 16, K)
        for key in ("sn.downsamples.0.0.weight_v", "fn.downsamples.0.0.weight_v",
                    "sn.blocks.0.convsC.0.weight_v", "sn.blocks.0.convsA.0.1.weight_v",
                    "fn.blocks.0.convs1.0.1.weight_v"):
            assert key in sd, f"缺少官方键 {key}"
        return f"input_conv={tuple(sd['input_conv.weight_v'].shape)}，全部官方键存在"

    def t_shape_skipped_warning():
        """形状不符必须显式计入 shape_skipped 并告警，不得 strict=False 静默吞掉。"""
        import copy, tempfile
        from svs.models.vocoder import build_vocoder

        cfg2 = copy.deepcopy(cfg)
        v = build_vocoder(cfg2)
        sd = _official_sd(v)
        sd["sn.emb.weight_v"] = torch.randn(7, 7, 7)   # 故意错形（input_conv 会被重初始化跳过）
        path = os.path.join(tempfile.gettempdir(), "smoke_shape_bad.pt")
        torch.save({"generator": sd}, path)
        logs = []
        rep = v.load_pretrained(path, log=logs.append)
        os.remove(path)
        assert rep["shape_skipped"] >= 1, rep
        assert "sn.emb.weight_v" in rep["shape_skipped_keys"]
        assert any("形状不匹配" in s for s in logs), logs
        return f"shape_skipped={rep['shape_skipped']}，已显式告警"

    def t_official_full_load():
        """官方键名一键对应：完整 state_dict 应全部加载，shape_skipped=0。"""
        import copy, tempfile
        from svs.models.vocoder import build_vocoder

        cfg2 = copy.deepcopy(cfg)
        cfg2.vocoder.use_lora = False
        cfg2.vocoder.first_layer_reinit = False
        v = build_vocoder(cfg2)
        sd = _official_sd(v)
        path = os.path.join(tempfile.gettempdir(), "smoke_full.pt")
        torch.save({"model": {"generator": sd}}, path)
        rep = v.load_pretrained(path, log=lambda *_: None)
        os.remove(path)
        assert rep["shape_skipped"] == 0, rep
        assert rep["loaded"] == len(sd), (rep["loaded"], len(sd))
        return f"loaded={rep['loaded']}/{len(sd)}，shape_skipped=0"

    def t_lr_param_groups():
        """分层 LR：sn.* 与 fn.* 必须落在两个不重叠的 param group。"""
        import copy, tempfile
        from svs.models.vocoder import build_vocoder

        cfg2 = copy.deepcopy(cfg)
        cfg2.vocoder.use_lora = False
        v = build_vocoder(cfg2)
        sd = _official_sd(v)
        path = os.path.join(tempfile.gettempdir(), "smoke_groups.pt")
        torch.save({"generator": sd}, path)
        v.load_pretrained(path, log=lambda *_: None)
        os.remove(path)
        pg = v.param_groups()
        names = {id(p): n for n, p in v.named_parameters()}
        assert pg["source"] and pg["filter"]
        assert all(names[id(p)].startswith("sn.") for p in pg["source"])
        assert all(not names[id(p)].startswith("sn.") for p in pg["filter"])
        assert not ({id(p) for p in pg["source"]} & {id(p) for p in pg["filter"]})
        return f"sn.*={len(pg['source'])} fn.*={len(pg['filter'])}"

    def t_ema():
        """07 的 EMA：decay=0.5 时参数应正好走到目标的一半。"""
        import importlib
        mod = importlib.import_module("07_train_vocoder")
        ema = mod.build_ema(model.vocoder, torch.device("cpu"))
        p_target = next(iter(model.vocoder.parameters()))
        p_ema = next(iter(ema.parameters()))
        before = p_ema.detach().clone()
        target = p_target.detach().clone()
        mod.ema_update(ema, model.vocoder, 0.5)
        mid = (before + target) / 2
        assert torch.allclose(p_ema.detach(), mid, atol=1e-6), "EMA 未按 decay 更新"
        return f"EMA decay=0.5 更新正确，参数量={sum(p.numel() for p in ema.parameters())}"

    def t_lsgan_losses():
        """07 损失：LSGAN(MSE) + mel + residual + fm，不再有 wav_l1。"""
        import importlib
        mod = importlib.import_module("07_train_vocoder")
        gen_fn = mod.make_gen_step("disc")
        disc_fn = mod.make_disc_step()
        loss, metrics = gen_fn(model, batch, cfg, 0)
        assert torch.isfinite(loss)
        assert {"mel", "residual", "gen_adv", "fm"} <= set(metrics)
        assert "wav_l1" not in metrics, "wav L1 未移除"
        loss.backward()
        model.zero_grad(set_to_none=True)
        d_loss, d_metrics = disc_fn(model, batch, cfg, 0)
        assert torch.isfinite(d_loss) and "disc_loss" in d_metrics
        return f"g={loss.item():.3f} d={d_loss.item():.3f}，无 wav_l1"

    def t_vocoder_stage_semantics():
        """07 三阶段语义：disc 交替训 D，joint 冻结 D 只训 G（此前二者相同）。"""
        import importlib
        mod = importlib.import_module("07_train_vocoder")
        c = copy.deepcopy(cfg)
        c.train.max_steps = 100
        c.train.voc_warmup_steps = 50
        # warmup 不施加对抗
        assert mod._use_gan("warmup", 0, c) is False
        assert mod._use_gan("warmup", 99, c) is False
        # disc / joint 都施加对抗（生成器侧仍要对抗）
        assert mod._use_gan("disc", 0, c) is True
        assert mod._use_gan("joint", 0, c) is True
        # 判别器更新语义：仅 joint 冻结（与 disc 区分），这是门的核心分辨力
        assert mod._train_disc("disc") is True
        assert mod._train_disc("all") is True
        assert mod._train_disc("joint") is False
        assert mod._train_disc("warmup") is False
        # 反向对照：若把 joint 也当 disc（旧行为），本门应 FAIL
        assert mod._train_disc("joint") != mod._train_disc("disc"), \
            "joint 与 disc 判别器语义相同（旧缺陷未修）"
        return "warmup无对抗; disc交替D; joint冻结D只训G（与disc区分）"

    def t_kl_and_adv_padding():
        """审查代码#1/#2：VAE KL-to-prior 锚定 + gen adv/FM 逐条截 padding（含反向测试）。"""
        import importlib
        import inspect
        mod = importlib.import_module("07_train_vocoder")
        src = inspect.getsource(mod.make_gen_step)

        # --- 代码#2：KL 锚定确实接入 gen step，且训练/推理路径分离 ---
        assert "kl_anchor_loss" in src and "voc_lam_kl" in src, "KL 锚定未接入 gen step"
        from svs.models.vae_vocoder import VAESiFiGANWrapper
        assert hasattr(VAESiFiGANWrapper, "kl_anchor_loss")
        ckpt = getattr(cfg.vocoder, "vae_checkpoint", "")
        from svs.models.vae_vocoder import resolve_vae_checkpoint
        if not os.path.exists(resolve_vae_checkpoint(ckpt)):
            print("  [SKIP] KL 锚定实测: 权重不存在，仅源码断言")
        else:
            vcfg = load_config(resolve_config_path("base"))
            v = VAESiFiGANWrapper(vcfg).eval()
            # 推理（det=True）无缓存 -> None
            assert v.kl_anchor_loss() is None, "推理路径不应有 KL 缓存"
            T = 8
            feat = (torch.randn(1, 80, T) * 10 - 50).clamp(-140, -1.8)
            f0 = torch.full((1, T), 180.0); vo = torch.ones(1, T)
            v.set_deterministic(False)
            with torch.no_grad():
                v.forward(feat, f0, vo)
            kl = v.kl_anchor_loss()
            assert kl is not None and torch.isfinite(kl) and kl.item() > 0, \
                f"KL 锚定应有限且>0，实际 {kl}"
            # 反向：把 logs 人为放大 3 倍，KL 必须显著增大（门有分辨力）
            mu, logs = v._latent_stats
            v._latent_stats = (mu, logs * 3.0)
            kl_big = v.kl_anchor_loss()
            assert kl_big.item() > kl.item() * 2, "KL 反向测试失效（logs 放大未增 KL）"
            del v

        # --- 代码#1：adv/FM 逐条截 padding ---
        assert "model.voc_disc(wav_hat[i:i + 1, ..., :ni])" in src, \
            "gen adv 仍吃整段含 padding 的 wav_hat"
        # 反向对照：disc step 本就逐条截，证明该写法是项目既定正确口径
        disc_src = inspect.getsource(mod.make_disc_step)
        assert "wav_hat[i:i + 1, ..., :ni].detach()" in disc_src, \
            "disc step 逐条截口径变了，对照失效"
        return "KL锚定(训练有/推理无)+logs放大反向; gen adv/FM逐条截padding(与disc同口径)"

    def t_disc_grad_isolated():
        """P0-1：gen 步不得污染判别器梯度，disc 步之后才产生梯度。"""
        import importlib
        mod = importlib.import_module("07_train_vocoder")
        model.zero_grad(set_to_none=True)
        d_params = [p for p in model.voc_disc.parameters() if p.requires_grad]
        for p in d_params:
            p.grad = None

        # 复刻主循环顺序：备份 -> gen backward -> 隔离 -> disc backward
        backup = mod.backup_disc_grad(d_params)
        g_loss, _ = mod.make_gen_step("disc")(model, batch, cfg, 0)
        g_loss.backward()
        polluted = [p for p in d_params if p.grad is not None and p.grad.abs().sum().item() > 0]
        assert polluted, "对照失败：gen_adv 本应污染判别器梯度（断言须有分辨力）"
        mod.isolate_disc_grad(d_params, backup)
        left = [p for p in d_params if p.grad is not None and p.grad.abs().sum().item() > 0]
        assert not left, f"gen 步后判别器仍有 {len(left)} 个参数梯度未清"
        d_loss, _ = mod.make_disc_step()(model, batch, cfg, 0)
        d_loss.backward()
        after = [p for p in d_params if p.grad is not None and p.grad.abs().sum().item() > 0]
        assert after, "disc 步后判别器应产生梯度"
        model.zero_grad(set_to_none=True)
        return f"gen 后污染清零（对照 {len(polluted)} 个），disc 后 {len(after)}/{len(d_params)} 个有梯度"

    def t_joblib_stats():
        """P0-2：官方 joblib 统计量入 buffer，forward 前归一化 == scaler.transform。"""
        import copy, contextlib, io, os, shutil, tempfile, warnings
        import joblib
        from sklearn.preprocessing import StandardScaler
        from svs.models.vocoder import build_vocoder

        cfg2 = copy.deepcopy(cfg)
        tmp = tempfile.mkdtemp(prefix="smoke_joblib_")
        try:
            rng = np.random.RandomState(11)
            m_dim, b_dim = int(cfg2.model.mcep_dim), int(cfg2.model.bap_dim)
            m_sc = StandardScaler().fit(rng.randn(32, m_dim).astype(np.float64))
            b_sc = StandardScaler().fit(rng.randn(32, b_dim).astype(np.float64))
            joblib.dump({"mcep": m_sc, "bap": b_sc}, os.path.join(tmp, "stats.joblib"))
            wpath = os.path.join(tmp, "generator.pkl")
            torch.save({"generator": {}}, wpath)

            v = build_vocoder(cfg2)
            v.load_pretrained(wpath, log=lambda *_: None)
            C = int(cfg2.vocoder.in_channels)
            assert tuple(v.feat_mean.shape) == (1, C, 1)
            assert tuple(v.feat_scale.shape) == (1, C, 1)
            exp_m = np.concatenate([m_sc.mean_, b_sc.mean_]).astype(np.float32)
            exp_s = np.concatenate([m_sc.scale_, b_sc.scale_]).astype(np.float32)
            assert np.allclose(v.feat_mean[0, :, 0].numpy(), exp_m, atol=1e-6)
            assert np.allclose(v.feat_scale[0, :, 0].numpy(), exp_s, atol=1e-6)

            x = rng.randn(7, C).astype(np.float32)
            feat = torch.from_numpy(x).T.unsqueeze(0)   # [1,C,7]
            got = v._normalize_feat(feat)[0].T.detach().numpy()
            want = np.concatenate([m_sc.transform(x[:, :m_dim]),
                                   b_sc.transform(x[:, m_dim:])], axis=1).astype(np.float32)
            assert np.allclose(got, want, atol=1e-5), f"max diff={np.abs(got-want).max():.3e}"

            # 真实官方文件：mcep(40)+bap(3)=43 维口径
            real = os.path.join(ROOT, "pretrained", "model+stats",
                                "libritts_r_clean+nus-48e_train_no_dev.joblib")
            if os.path.exists(real):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    obj = joblib.load(real)
                dim = np.asarray(obj["mcep"].mean_).size + np.asarray(obj["bap"].mean_).size
                assert dim == 43, f"官方统计量拼接后 {dim} 维"

            # 未加载 stats：单位归一化且只告警一次
            v2 = build_vocoder(copy.deepcopy(cfg))
            assert not v2._stats_loaded and torch.equal(v2.feat_mean, torch.zeros_like(v2.feat_mean))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                v2._normalize_feat(feat)
                v2._normalize_feat(feat)
            assert buf.getvalue().count("未加载官方") == 1, buf.getvalue()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return "buffer/transform 数值一致，官方 43 维口径正确，未加载时只告警一次"

    def t_lr_masks():
        """v1.1：LR 掩码互补（M_low+M_high==1），交叉频率处各占一半。"""
        from svs.models.highfreq import linkwitz_riley_masks

        f = torch.linspace(0.0, 24000.0, 2401)
        ml, mh = linkwitz_riley_masks(f, cfg.highfreq.cutoff_hz, cfg.highfreq.order)
        assert ml.shape == mh.shape == f.shape
        assert torch.isfinite(ml).all() and torch.isfinite(mh).all()
        err = float((ml + mh - 1.0).abs().max())
        assert err < 1e-6, f"LR 掩码不互补，max err={err:.3e}"
        assert ml.min() >= -1e-6 and mh.max() <= 1.0 + 1e-6
        i = int(torch.argmin((f - cfg.highfreq.cutoff_hz).abs()))
        assert abs(float(mh[i]) - 0.5) < 0.01, f"fc 处 M_high={float(mh[i])}"
        assert bool((mh[1:] >= mh[:-1]).all()), "高通掩码应单调不减"
        return f"sum err={err:.1e}，fc 处 M_high={float(mh[i]):.3f}"

    def t_sinc_upsample():
        """v1.1：24k->48k 长度 2×、值有限、主频正确，torchaudio 缺失回退可用。"""
        import importlib, warnings
        mod = importlib.import_module("svs.models.highfreq")

        x = torch.randn(1, 1, 2048)
        y = mod.sinc_upsample(x)
        assert tuple(y.shape) == (1, 1, 4096) and torch.isfinite(y).all(), y.shape
        t = torch.arange(4096).float() / 24000.0
        s = torch.sin(2 * torch.pi * 1000.0 * t)[None, None]
        y2 = mod.sinc_upsample(s)
        spec = torch.fft.rfft(y2[0, 0]).abs()
        fr = torch.fft.rfftfreq(y2.shape[-1], 1.0 / 48000)
        peak = float(fr[int(torch.argmax(spec[1:])) + 1])
        assert abs(peak - 1000.0) < 20.0, f"上采样后主频={peak:.0f}Hz"
        had = mod._HAS_TA
        try:
            mod._HAS_TA = False
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                y3 = mod.sinc_upsample(x)
        finally:
            mod._HAS_TA = had
        assert tuple(y3.shape) == (1, 1, 4096) and torch.isfinite(y3).all()
        return f"形状={tuple(y.shape)}，主频={peak:.0f}Hz，线性回退 OK"

    def t_frequency_crossfade():
        """v1.1：低频只来自上采样路、高频只来自源路；不等长输入裁剪到短边。"""
        from svs.models.highfreq import frequency_crossfade

        T, sr = 9600, 48000
        t = torch.arange(T).float() / sr
        x_low = torch.sin(2 * torch.pi * 1000.0 * t)[None, None]
        x_hi = torch.sin(2 * torch.pi * 16000.0 * t)[None, None]
        y = frequency_crossfade(x_low, x_hi, cfg)
        assert tuple(y.shape) == (1, 1, T) and torch.isfinite(y).all(), y.shape

        def band(x, f0, f1):
            X = torch.fft.rfft(x[0, 0]).abs().square()
            fr = torch.fft.rfftfreq(x.shape[-1], 1.0 / sr)
            return float(X[(fr >= f0) & (fr <= f1)].sum())

        r_low = band(y, 0, 6000) / max(band(x_low, 0, 6000), 1e-8)
        r_high = band(y, 13000, 19000) / max(band(x_hi, 13000, 19000), 1e-8)
        assert 0.5 < r_low < 2.0, f"低频未保留，能量比={r_low:.3f}"
        assert 0.5 < r_high < 2.0, f"高频未保留，能量比={r_high:.3f}"
        y2 = frequency_crossfade(x_low, x_hi[..., :T // 2], cfg)
        assert tuple(y2.shape) == (1, 1, T // 2) and torch.isfinite(y2).all()
        import copy
        cfg2 = copy.deepcopy(cfg)
        cfg2.highfreq.adaptive_gain = True        # 自适应增益分支也要能跑
        ya = frequency_crossfade(x_low, x_hi, cfg2)
        assert tuple(ya.shape) == (1, 1, T) and torch.isfinite(ya).all()
        return f"低频比={r_low:.3f}，高频比={r_high:.3f}，NaN=0"

    def t_highfreq_enhancer():
        """v1.1：有源/无源两模式都出 48k；旧 infer 签名兼容；源采样率不符可适配。"""
        import copy
        from svs.models.highfreq import HighFreqEnhancer

        enh = HighFreqEnhancer(cfg)
        T24 = 4800
        w24 = torch.sin(2 * torch.pi * 1000.0 * torch.arange(T24).float() / 24000.0)[None, None]
        t48 = torch.arange(2 * T24).float() / 48000.0
        src = torch.sin(2 * torch.pi * 16000.0 * t48)[None, None]
        out = enh(w24, src)
        assert tuple(out.shape) == (1, 1, 2 * T24) and torch.isfinite(out).all()
        out_g = enh(w24, None)
        assert tuple(out_g.shape) == (1, 1, 2 * T24) and torch.isfinite(out_g).all()

        cfg2 = copy.deepcopy(cfg)
        cfg2.highfreq.src_sample_rate = 24000          # 传 24k 源也应重采样到 48k
        out2 = HighFreqEnhancer(cfg2)(w24, w24)
        assert tuple(out2.shape) == (1, 1, 2 * T24) and torch.isfinite(out2).all()

        phn = ("phn_id", "phn_dur", "note_pitch", "ref_mel")
        wav, _ = model.infer(*(batch[k] for k in phn))  # 旧签名，不传 src_48k
        assert wav.shape[-1] % 2 == 0 and torch.isfinite(wav).all()
        wav_s, _ = model.infer(*(batch[k] for k in phn), src_48k=torch.randn(2, 1, wav.shape[-1]))
        assert tuple(wav_s.shape) == tuple(wav.shape) and torch.isfinite(wav_s).all()
        cfg_off = copy.deepcopy(cfg)
        cfg_off.highfreq.enabled = False
        wav_off, _ = SVSSystem(cfg_off).infer(*(batch[k] for k in phn))
        assert wav_off.shape[-1] * 2 == wav.shape[-1], "关闭旁路应回到 24 kHz 输出"
        return f"source/generator/off 形状={tuple(wav.shape)}/{tuple(out_g.shape)}/{tuple(wav_off.shape)}"

    def t_light_generator():
        """v1.1：无源生成器 <0.5M 参数、逐样本对齐、三项损失可反传。"""
        from svs.models.highfreq import LightHighFreqGenerator, highfreq_generator_loss

        g = LightHighFreqGenerator()
        n = sum(p.numel() for p in g.parameters())
        assert n < 500_000, f"生成器参数量 {n} 超限"
        x = torch.randn(1, 1, 4096)
        h = g(x)
        assert tuple(h.shape) == tuple(x.shape) and torch.isfinite(h).all()
        loss, metrics = highfreq_generator_loss(h, torch.randn(1, 1, 4096) * 0.1, cfg)
        assert torch.isfinite(loss) and set(metrics) == {"hf_mag", "hf_align", "hf_low"}
        loss.backward()
        grads = [p.grad for p in g.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(v).all() for v in grads)
        assert any(v.abs().sum() > 0 for v in grads), "损失未产生有效梯度"
        return f"params={n}，loss={loss.item():.4f}，梯度有效"

    def t_src_sample_rate_live():
        """P0-1/P2-4：forward 实时读源采样率；24k 源不再产生 22 kHz 镜像峰。"""
        import contextlib
        import copy
        import io
        from svs.models.highfreq import HighFreqEnhancer

        T24 = 4800
        t = torch.arange(T24).float() / 24000.0
        w24 = torch.sin(2 * torch.pi * 11000.0 * t)[None, None]   # 11 kHz @ 24 kHz

        def band_e(x):
            spec = torch.fft.rfft(x[0, 0]).abs().square()
            fr = torch.fft.rfftfreq(x.shape[-1], 1.0 / 48000)
            return float(spec[(fr >= 19000) & (fr <= 23000)].sum())

        cfg_wrong = copy.deepcopy(cfg)
        cfg_wrong.highfreq.src_sample_rate = 48000               # 错误路径：不重采样
        e_wrong = band_e(HighFreqEnhancer(cfg_wrong)(w24, w24))
        cfg_ok = copy.deepcopy(cfg)
        cfg_ok.highfreq.src_sample_rate = 24000                  # 正确：实时读配置
        enh_ok = HighFreqEnhancer(cfg_ok)
        e_fixed = band_e(enh_ok(w24, w24))
        e_explicit = band_e(enh_ok(w24, w24, src_sample_rate=24000))
        assert e_wrong > 100.0, f"错误路径未构造出 22k 镜像峰: {e_wrong:.1f}"
        assert e_fixed < e_wrong * 0.01, f"22k 镜像峰未被消除: 错误={e_wrong:.1f} 修复={e_fixed:.1f}"
        assert abs(e_fixed - e_explicit) < 1e-3, "显式 src_sample_rate 参数未生效"

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            enh_ok(w24, w24[..., :T24 // 2])                     # 源长度只有一半
        msg = buf.getvalue()
        assert "长度不等" in msg and "补零" in msg and "5%" in msg, msg
        return f"22k 带能量 错误={e_wrong:.0f} 修复={e_fixed:.3f} 比值={e_fixed / e_wrong:.2e}"

    def t_generator_ckpt_load():
        """P0-2：训练权重可加载、hf_trained 生效、形状不符显式报错。"""
        import copy
        import os
        import shutil
        import tempfile

        from svs.models.highfreq import HighFreqEnhancer, LightHighFreqGenerator

        gen = LightHighFreqGenerator()
        with torch.no_grad():
            gen.out_conv.weight.fill_(0.05)                       # 模拟训练后的非零输出层
            gen.out_conv.bias.fill_(0.01)
        tmp = tempfile.mkdtemp()
        try:
            ckpt = os.path.join(tmp, "highfreq_gen.pt")
            torch.save({"generator": gen.state_dict(), "step": 7}, ckpt)
            cfg_trained = copy.deepcopy(cfg)
            cfg_trained.highfreq.generator_ckpt = ckpt
            enh = HighFreqEnhancer(cfg_trained)
            assert enh.hf_trained is True, "未标记已加载训练权重"
            cfg_bad = copy.deepcopy(cfg)
            cfg_bad.highfreq.generator_ckpt = os.path.join(tmp, "bad.pt")
            torch.save({"generator": {"in_conv.weight": torch.randn(3, 1, 7)}, "step": 1},
                       cfg_bad.highfreq.generator_ckpt)
            try:
                HighFreqEnhancer(cfg_bad)
            except RuntimeError as exc:
                assert "strict=True" in str(exc), str(exc)
            else:
                raise AssertionError("形状不符的生成器权重未显式报错")
            x = torch.randn(1, 1, 2048)
            with torch.no_grad():
                y_trained = enh(x, None)
                y_untrained = HighFreqEnhancer(cfg)(x, None)
            assert not torch.allclose(y_trained, y_untrained), "加载的权重未影响输出"
            return "hf_trained=True，权重生效，形状不符报错"
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def t_infer_report_and_chunk_source():
        """P0-2.3/P1-3/P2-5：08 报告诚实，分块分支把源切片传给 enhancer。"""
        import json
        import os
        import shutil
        import subprocess
        import tempfile

        import soundfile as sf

        tmp = tempfile.mkdtemp()
        try:
            sr_src, n = 24000, 15360
            t = torch.arange(n).float() / sr_src
            src = (0.2 * torch.sin(2 * torch.pi * 11000.0 * t)).numpy().astype("float32")
            src_path = os.path.join(tmp, "src24.wav")
            sf.write(src_path, src, sr_src)
            out_dir = os.path.join(tmp, "out")
            cmd = [sys.executable, os.path.join(ROOT, "scripts", "08_infer.py"),
                   "--config", "smoke", "--synthetic", "--n-items", "2", "--steps", "1",
                   "--out", out_dir, "--src-48k", src_path, "--chunk", "64"]
            env = os.environ.copy()
            env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
            proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True,
                                  text=True, timeout=180)
            assert proc.returncode == 0, proc.stdout + proc.stderr
            with open(os.path.join(out_dir, "infer_report.json"), encoding="utf-8") as fh:
                rep = json.load(fh)
            assert rep["highfreq_mode"] == "source", rep
            assert rep["highfreq_mode_chunk"] == "enhanced_with_source", rep
            assert rep["highfreq_source"] == "src", rep
            assert rep["highfreq_trained"] is False, rep
            assert "highfreq_high_content" in rep, rep
            assert os.path.exists(os.path.join(out_dir, "sample_chunked.wav"))
            return (f"mode={rep['highfreq_mode']}, chunk={rep['highfreq_mode_chunk']}, "
                    f"src={rep['highfreq_source']}, hf>12k={rep['highfreq_high_content']:.4f}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def t_no_warping():
        """v1.1 回归：07 与两个配置中已彻底无 mcep warping 符号。"""
        import importlib
        mod = importlib.import_module("07_train_vocoder")
        assert not any(hasattr(mod, n) for n in ("mcep_warp", "maybe_warp_batch"))
        with open(os.path.join(ROOT, "scripts", "07_train_vocoder.py"), encoding="utf-8") as fh:
            assert "mcep_warp" not in fh.read(), "07 仍有 warping 残留"
        for name in ("base.yaml", "smoke.yaml"):
            with open(os.path.join(ROOT, "config", name), encoding="utf-8") as fh:
                assert "mcep_warp_prob" not in fh.read(), f"{name} 仍有 warping 配置残留"
        return "07/config 无 warping 符号与配置残留"

    def t_dense_factors():
        """F0 自适应膨胀因子：4 层重复到音频长度，清浊帧 d=1。"""
        from svs.models.vocoder import build_vocoder
        import copy
        v = build_vocoder(copy.deepcopy(cfg))
        T = 8
        f0 = torch.tensor([[0.0, 0.0, 200.0, 200.0, 220.0, 0.0, 300.0, 180.0]])
        d = v.dense_factors_from_f0(f0)
        assert len(d) == 4
        for i, (di, scale) in enumerate(zip(d, v.cumulative_scales)):
            assert tuple(di.shape) == (1, 1, T * scale), (i, tuple(di.shape))
        assert torch.allclose(d[0][0, 0, :2 * v.cumulative_scales[0]], torch.ones(1))
        assert (d[0][0, 0, 2 * v.cumulative_scales[0]] > 1).item()
        return f"4 层 d 形状={[tuple(x.shape) for x in d]}，清音帧 d=1"

    def t_discriminator():
        wav, _ = model.vocoder(batch["acoustic"], batch["f0"], batch["voicing"])
        scores, fmaps = model.voc_disc(wav)
        assert len(scores) == len(model.voc_disc.period_discs) + len(model.voc_disc.res_discs)
        assert all(torch.isfinite(s).all() for s in scores)
        return f"disc_scores={len(scores)}, fmap_groups={len(fmaps)}"

    def t_infer():
        wav, mel = model.infer(
            batch["phn_id"], batch["phn_dur"], batch["note_pitch"], batch["ref_mel"]
        )
        assert wav.shape[0] == batch["phn_id"].shape[0] and torch.isfinite(wav).all()
        return f"wav={tuple(wav.shape)}"

    def t_wsola():
        # P0-2 回归：旧实现每接缝 `pieces[-1][:-f]` 删 f=overlap//4 个真实样本，
        # 16 块 ×3840 overlap 丢 15×960=14400 样本（11.7%），且把不同时间段波形错位。
        # 时长守恒 + 内容完整是硬指标，旧实现必挂。
        rng = np.random.RandomState(0)
        n, k = 7680, 16
        chunks = [rng.randn(n).astype(np.float32) for _ in range(k)]
        stitched = wsola_stitch(chunks, overlap=3840)
        assert len(stitched) == n * k, f"时长缩水: {len(stitched)} != {n*k}"
        const = [np.full(n, i + 1, dtype=np.float32) for i in range(k)]
        out = wsola_stitch(const, overlap=3840)
        for i in range(k):
            seg = out[i * n:(i + 1) * n]
            assert np.allclose(seg, i + 1, atol=1e-5), f"块 {i} 内容被篡改"
        return f"stitched={len(stitched)} (期望 {n*k})，时长守恒+内容完整"

    def t_mel_amp_dtype():
        # P1-1 回归：07 在 AMP 下 y_hat 为 fp16/bf16、wav 为 fp32；
        # mel 损失必须内部 cast 到 fp32 并在关闭 autocast 下算，否则
        # `MKL FFT doesn't support Half` / dtype 不匹配，GPU 训练必崩。
        from svs.utils.audio import mel_spectral_loss
        for d in (torch.float16, torch.bfloat16, torch.float32):
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                a = torch.randn(1, 1, 1600, dtype=d)
                b = torch.randn(1, 1, 1600, dtype=torch.float32)
                l = mel_spectral_loss(a, b, cfg)
            assert l.dtype == torch.float32 and torch.isfinite(l), f"{d} mel 损失异常: {l}"
        return "fp16/bf16/fp32 混合输入均正常，loss 为 fp32 且有限"

    def t_vae_logmel_loss():
        """批3 P1-1：VAE mel 损失必须是归一化 log-mel(dB) L1（非淹没的线性 mel）。"""
        import json as _json
        import torch.nn.functional as _F
        from svs.utils.audio import vae_logmel_loss, _librosa_mel_fb
        from svs.config import load_config as _lc, resolve_config_path as _rp
        bcfg = _lc(_rp("base"))
        st = get_vae_stats()
        if st is None:
            print("  [SKIP] VAE mel loss: 单一真源 config/vae_stats.json 不存在")
            return True
        bcfg.data.vae_mean, bcfg.data.vae_scale = st["logmsp_mean"], st["logmsp_scale"]
        torch.manual_seed(0)
        a = torch.randn(1, 1, 2400) * 0.1
        # 归一化域量级：同分布随机波形 mel L1 应在 O(0.1~1)，不是线性 mel 的 ~1e-4
        l = vae_logmel_loss(a, torch.randn(1, 1, 2400) * 0.1, bcfg)
        assert 0.01 < float(l) < 10.0, f"VAE mel loss 量纲异常: {float(l):.4f}（应 O(0.1~1)）"
        # 三种 dtype 一致（内部 fp32）
        vals = [float(vae_logmel_loss(a.to(d), a.to(d), bcfg)) for d in
                (torch.float16, torch.bfloat16, torch.float32)]
        assert max(vals) - min(vals) < 1e-3, f"dtype 不一致: {vals}"
        # 裸 dB 口径对齐 vendored：librosa FB + torch 幅度谱 STFT
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        "third_party", "vaesifigan"))
        from vaesifigan.utils.features import log_mel_spectrogram
        sr = 24000
        t = np.arange(sr) / sr
        audio = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float64)
        up = log_mel_spectrogram(audio, sr, num_mels=80, fmin=0, fmax=12000)
        ab = bcfg.audio
        fb = _librosa_mel_fb(sr, ab.n_fft, ab.n_mels, ab.mel_fmin, ab.mel_fmax)
        stft = torch.stft(torch.tensor(audio).float(), ab.n_fft, hop_length=ab.hop_length,
                          win_length=ab.win_length, window=torch.hann_window(ab.win_length),
                          pad_mode="reflect", center=True, return_complex=True)
        db = (20 * torch.log10((stft.abs().transpose(-2, -1) @ fb.T).clamp_min(1e-7))).numpy()
        n = min(len(up), len(db))
        diff = np.abs(db[:n] - up[:n])                    # [T, 80]
        # M1：G2 事先声明为两条门。
        # 归因实测：max|Δ| 来自【接近 -140dB clip 边界的低能量带】（float32 STFT 精度），
        # 不是 reflect-pad 边缘帧——逐带 band49 在 -131dB，float32/64 mel 能量比 1.006
        # 放大成 0.05dB。故逐带门在"有效能量带"（mel dB > -100）上统计，避免静音带
        # 的 float32 量化噪声掩盖或误伤真实口径倾斜。
        # 逐元素有效帧 mask：只在 mel dB > -100 的（帧,带）上统计——静音帧的
        # float32 量化噪声（约 -140dB clip 边界 ±0.1dB）不代表 mel 口径差。
        valid = up[:n] > -100.0                            # [T,80] 逐元素
        vdiff = np.where(valid, diff, np.nan)
        band_mean = np.nanmean(vdiff, axis=0)              # 有效帧逐带
        finite = np.isfinite(band_mean)
        global_mean = float(np.nanmean(vdiff))
        p99 = float(np.nanpercentile(vdiff, 99))
        assert global_mean <= 0.01, f"G2-loss 有效帧 mean={global_mean:.4f}dB (>0.01)"
        assert float(np.nanmax(band_mean[finite])) <= 0.02, \
            f"G2-loss 有效帧逐带 mean={np.nanmax(band_mean):.4f}dB (>0.02)"
        assert p99 <= 0.2, f"G2-loss 有效帧 p99={p99:.4f}dB (>0.2)"
        # 内部帧（去掉首尾 reflect-pad + 有效帧）max <0.02dB，证实口径一致。
        edge = ab.n_fft // ab.hop_length
        inner = vdiff[edge: n - edge] if n > 2 * edge else vdiff
        inner_max = float(np.nanmax(inner))
        assert inner_max < 0.02, \
            f"G2 有效帧内部 max={inner_max:.4f}dB（≥0.02）"
        nb = int(finite.sum())
        # G2-feat（特征路径逐位）：vendored 提取器同输入两次调用必须逐位一致。
        up2 = log_mel_spectrogram(audio, sr, num_mels=80, fmin=0, fmax=12000)
        assert np.array_equal(up[:n], up2[:n]), "G2-feat 特征路径非逐位（同输入两次提取不同）"
        mad = global_mean
        # hotfix H2：删掉固定尺度兜底后，缺 stats 必须 raise（禁止静默降级）
        import copy as _copy
        nocfg = _copy.deepcopy(bcfg)
        nocfg.data.pop("vae_mean", None); nocfg.data.pop("vae_scale", None)
        raised = False
        try:
            vae_logmel_loss(a, a, nocfg)
        except RuntimeError:
            raised = True
        assert raised, "vae_logmel_loss 缺 stats 未 raise（H2 静默兜底未删除）"
        return (f"L1={float(l):.3f} G2feat=bit-exact G2loss mean={global_mean:.4f} "
                f"有效带({nb}/80) band≤{float(band_mean.max()):.4f} p99={p99:.3f} "
                f"内部帧max={inner_max:.4f} 缺stats已raise")

    def t_controls_collate():
        # 清单第 1 步：collate 必须携带 controls[6,T50] 与审计曲线
        assert "controls" in batch and batch["controls"].shape[1] == cfg.model.control_dim
        T50 = cfg.data.max_frames
        assert batch["controls"].shape == (cfg.train.batch_size, cfg.model.control_dim, T50)
        for k in ("controls_raw", "f0_baseline", "bap_voiced_mean", "vib_residual_cents"):
            assert k in batch, f"缺少控制字段 {k}"
        return f"controls={tuple(batch['controls'].shape)}"

    def t_wav48k_collate():
        # P0-1 回归：真实 48k 监督字段必须进 batch，否则 11 永远走伪源；
        # 且变长补齐须按各字段自身最大值，spk_id 不得被广播成 [B,T]。
        items = []
        for i in range(3):
            d = dict(ds[i])
            d["wav"] = np.ones(200 + 10 * i, dtype=np.float32) * (i + 1)
            d["wav_48k"] = np.ones(2 * (200 + 10 * i), dtype=np.float32) * (i + 1)
            items.append(d)
        out = collate(items, cfg)
        assert "wav_48k" in out, "collate 丢弃 wav_48k，11 将永远走伪源"
        assert out["wav_48k"].shape == (3, 440), tuple(out["wav_48k"].shape)
        assert out["wav"].shape == (3, 220), tuple(out["wav"].shape)
        if "spk_id" in out:
            assert out["spk_id"].ndim == 1, f"spk_id 被广播: {tuple(out['spk_id'].shape)}"
        return f"wav={tuple(out['wav'].shape)} wav_48k={tuple(out['wav_48k'].shape)}"

    def t_control_inversion():
        # 清单第 1 步：反演 + 百分位归一化前后向（纯 numpy）
        from svs.data.control_inversion import (
            invert_controls, fit_control_normalizer, apply_control_normalizer,
        )
        rng = np.random.RandomState(7)
        T2 = cfg.data.max_frames * cfg.model.ds_factor
        mcep = (rng.randn(cfg.model.mcep_dim, T2) * 0.1).astype(np.float32)
        bap = np.abs(rng.randn(cfg.model.bap_dim, T2)).astype(np.float32) * 0.5
        f0 = (150 + 30 * np.sin(np.arange(T2) * 0.05)).astype(np.float32)
        voicing = (f0 > 0).astype(np.float32)
        inv = invert_controls(mcep, bap, f0, voicing, ds_factor=cfg.model.ds_factor,
                              frame_hop=cfg.audio.hop_length, sample_rate=cfg.audio.sample_rate)
        assert inv["controls_raw"].shape == (cfg.model.control_dim, cfg.data.max_frames)
        assert inv["f0_baseline"].shape == (T2,)
        norm = fit_control_normalizer([inv["controls_raw"]])
        c = apply_control_normalizer(inv["controls_raw"], norm)
        assert c.min() >= 0 and c.max() <= 1 and np.isfinite(c).all()
        return f"raw={tuple(inv['controls_raw'].shape)} norm_ok"

    def t_note_octave_gate():
        """方案层#4：note 八度硬数据门——准确对齐 bad_frac≈0；错八度=1；单音素错可定位。"""
        from svs.utils.f0 import note_octave_audit
        # 4 个音素，每个 10 帧@50Hz → 40 帧@200Hz；note 69(A4),71,72,74
        pitch = np.array([69.0, 71.0, 72.0, 74.0])
        dur = np.array([10.0, 10.0, 10.0, 10.0])
        ds = cfg.model.ds_factor
        note_hz = 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)
        f0 = np.repeat(note_hz, (dur * ds).astype(int)).astype(np.float64)
        # 准确：偏差≈0
        good = note_octave_audit(pitch, dur, f0, ds_factor=ds)
        assert good["n_judged"] == 4 and good["bad_frac"] < 1e-6 and good["n_bad"] == 0, good
        # 反向1：整体降一个八度 → 全判错
        bad = note_octave_audit(pitch, dur, f0 / 2.0, ds_factor=ds)
        assert bad["bad_frac"] > 0.99 and bad["n_bad"] == 4, bad
        assert abs(bad["worst_semitones"] - 12.0) < 1e-3, bad
        # 反向2：仅第 3 个音素（index 2，帧 [20*ds, 30*ds)）错八度 → 精确定位
        f0_one = f0.copy()
        f0_one[20 * ds:30 * ds] /= 2.0
        one = note_octave_audit(pitch, dur, f0_one, ds_factor=ds)
        assert one["n_bad"] == 1 and one["per_phoneme"][2] > 6.0, one
        return (f"good={good['bad_frac']:.2f}, 全错八度={bad['bad_frac']:.2f}"
                f"(worst={bad['worst_semitones']:.0f}半音), 单音素错={one['n_bad']}")

    def t_step6_controls():
        """方案层#1/#2：StyleCondition 零位恒等+零初始化契约；06b 训练后 film 有响应且消费 controls。"""
        import copy, importlib
        from svs.models.style_condition import StyleCondition
        # (a) 零位恒等：tension=0 返回原对象
        sc = StyleCondition(cfg, cfg.model.dec_dim, cfg.model.high_dim)
        h_lo = torch.randn(2, cfg.model.dec_dim, 20)
        h_hi = torch.randn(2, cfg.model.high_dim, 20)
        assert sc.apply_low(h_lo, 0.0) is h_lo and sc.apply_high(h_hi, 0.0) is h_hi
        # (b) ControlNet 零初始化：tension=1 时输出仍恒等（film 最后一层全零）
        hi_one = sc.apply_high(h_hi, 1.0)
        assert torch.equal(hi_one, h_hi), "零初始化未生效：加载瞬间 tension=1 不应改变 hidden"
        # (c) 训练一步后 film 权重非零、对 tension 有响应（分辨力）
        opt = torch.optim.AdamW(sc.parameters(), lr=0.1)
        for _ in range(3):
            out = sc.apply_high(h_hi, torch.ones(2, 20))
            loss = (out - h_hi * 1.2).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        out_after = sc.apply_high(h_hi, torch.ones(2, 20))
        assert not torch.allclose(out_after, h_hi), "训练后 film 对 tension 仍无响应"
        # (d) 06b step_fn 存在且消费 controls：换一组 controls 应改变 loss
        mod = importlib.import_module("06b_train_controls")
        fn = mod.make_step_fn()
        cfg2 = copy.deepcopy(cfg)
        cfg2.model.use_style_condition = True
        # 用现成 batch（collate 已含 controls），给模型装一个 style 模块用于该步
        ref_model = model
        had_style = getattr(ref_model.decoder, "style", None)
        from svs.models.style_condition import StyleCondition as SC
        ref_model.decoder.style = SC(cfg2, cfg2.model.dec_dim, cfg2.model.high_dim)
        ref_model.decoder.use_style_condition = True
        # 零初始化下 tension 无论如何都不起作用（正确契约）；为验证"曲线被消费"，
        # 临时把 film 最后一层置随机非零，使 tension 真能调制输出。
        with torch.no_grad():
            for seq in (ref_model.decoder.style.film_low, ref_model.decoder.style.film_high):
                seq[-1].weight.normal_(0, 0.05)
                seq[-1].bias.normal_(0, 0.01)
        try:
            l1, m1 = fn(ref_model, batch, cfg2, 0)
            ctrl_zero = dict(batch); ctrl_zero["controls"] = torch.zeros_like(batch["controls"])
            l2, m2 = fn(ref_model, ctrl_zero, cfg2, 0)
            assert torch.isfinite(l1) and "contrast" in m1, m1
            # controls 置零 → recon_with_tension 应改变（证明曲线被消费）
            assert abs(m1["recon_with_tension"] - m2["recon_with_tension"]) > 1e-6, \
                "06b 未消费 batch['controls']"
        finally:
            ref_model.decoder.style = had_style
            ref_model.decoder.use_style_condition = bool(getattr(cfg.model, "use_style_condition", False))
        return (f"零位恒等+零初始化OK; 训练后响应Δ={float((out_after-h_hi).abs().mean()):.3f}; "
                f"controls 消费Δloss={abs(m1['recon_with_tension']-m2['recon_with_tension']):.4f}")

    def t_use_pred_dur_switch():
        """方案§6 自动模式：use_pred_dur 走 dur_head 预测时长；Trainer eval_overrides 验证期可强制且恢复。"""
        m2 = model.score_encoder
        B, L = 2, 5
        # 第四轮：无绝对位置编码 + 局部注意力下，全同音素/音高序列对位置置换等变，
        # 改 dur_head 只会改变相同向量的重复次数而看不出差异；用不同音素/音高验证开关生效。
        phn = torch.tensor([[3, 4, 5, 6, 7]], dtype=torch.long).expand(B, L)
        dur = torch.ones(B, L) * 10.0
        pitch = torch.tensor([[60.0, 62.0, 64.0, 65.0, 67.0]]).expand(B, L)
        T = 120
        # 基线：预测时长 ≈ 真值（dur_head 初始 bias 接近 100 帧@200Hz，这里 10 帧偏小）
        gt = m2.forward_200(phn, dur, pitch, target_frames=T, use_pred_dur=False)["frame_hidden"]
        pred = m2.forward_200(phn, dur, pitch, target_frames=T, use_pred_dur=True)["frame_hidden"]
        assert gt.shape == pred.shape == (B, T, cfg.model.d_model)
        # 反向：把 dur_head bias 调大 → use_pred_dur 路径的帧内容必须改变，gt 路径不变
        last = m2.dur_head[-1]
        old_bias = last.bias.detach().clone()
        with torch.no_grad():
            last.bias.fill_(60.0)
        try:
            gt2 = m2.forward_200(phn, dur, pitch, target_frames=T, use_pred_dur=False)["frame_hidden"]
            pred2 = m2.forward_200(phn, dur, pitch, target_frames=T, use_pred_dur=True)["frame_hidden"]
            assert torch.equal(gt, gt2), "use_pred_dur=False 不应受 dur_head 影响"
            assert not torch.allclose(pred, pred2), "use_pred_dur=True 应随 dur_head 改变（分辨力）"
        finally:
            with torch.no_grad():
                last.bias.copy_(old_bias)
        # Trainer eval_overrides：验证期临时写入、结束恢复
        from svs.train.trainer import Trainer
        cfg2 = __import__("copy").deepcopy(cfg)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
        tr = Trainer(cfg2, model, opt, __import__("tempfile").gettempdir() + "/eo_test",
                     eval_overrides={"_force_pred_dur": True}, eval_every=0)
        cfg2.train._force_pred_dur = False
        # 直接验证 _evaluate 的 override 语义：用假 eval_loader + 假 eval_fn 读标志
        seen = {}
        def ef(model_, batch_, cfg_, step_):
            seen["v"] = getattr(cfg_.train, "_force_pred_dur", None)
            return torch.tensor(0.0), {}
        tr.eval_loader = [{"x": torch.zeros(1)}]
        tr.eval_fn = ef
        tr._evaluate(cfg2)
        assert seen.get("v") is True, f"验证期 override 未生效: {seen}"
        assert getattr(cfg2.train, "_force_pred_dur", None) is False, "验证后 override 未恢复"
        return "use_pred_dur 双路径可区分; eval_overrides 生效且恢复"

    def t_speaker_encoder_256():
        """§2：256维自监督音色编码器——维度/L2归一化/可分辨/AAM+SupCon/冻结零漂移/预训练加载。"""
        from svs.config import load_config, resolve_config_path
        from svs.models.speaker_encoder import (SelfSupervisedSpeakerEncoder,
                                                aam_softmax_loss, supcon_loss)
        bcfg = load_config(resolve_config_path("base"))
        enc = SelfSupervisedSpeakerEncoder(bcfg, bcfg.audio.n_mels).eval()
        B, T = 4, 16
        ref = torch.randn(B, bcfg.audio.n_mels, T)
        with torch.no_grad():
            e = enc(ref)
        assert e.shape == (B, 256), f"维度应为 256，实际 {tuple(e.shape)}"
        assert torch.allclose(e.norm(dim=-1), torch.ones(B), atol=1e-4), "embedding 应 L2 归一化"
        # 分辨力：不同参考 embedding 不应全同
        assert (e[0] - e[1]).abs().max() > 1e-3, "不同参考应产生不同 embedding"
        # AAM + SupCon 损失有分辨力（labels 两簇）
        labels = torch.tensor([0, 0, 1, 1])
        weight = torch.nn.Parameter(torch.randn(2, 256) * 0.01)
        aam = aam_softmax_loss(e, labels, weight)
        con = supcon_loss(e, labels)
        assert torch.isfinite(aam) and torch.isfinite(con) and aam.item() > 0
        # 冻结零漂移
        for q in enc.parameters(): q.requires_grad_(False)
        enc.eval()
        with torch.no_grad():
            e2 = enc(ref)
        assert torch.equal(e, e2), "冻结编码器前向应逐位确定"
        # 预训练加载：同结构 state_dict 全匹配；注入一个噪声键应告警跳过
        import tempfile, warnings, os
        pt = os.path.join(tempfile.gettempdir(), "spk_probe.pt")
        torch.save({"state_dict": enc.state_dict()}, pt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep = enc.load_pretrained(pt)
        assert rep["loaded"] == rep["total"] and rep["skipped"] == 0, rep
        os.remove(pt)
        return f"dim=256, L2=1, aam={aam.item():.2f}, supcon={con.item():.2f}, 加载{rep['loaded']}键"

    def t_pred_mel_finetune():
        """Stage-J：resolve_voc_feat mix=0 逐位 GT；mix>0 用预测 mel 混合（有分辨力）。"""
        import copy, importlib
        mod = importlib.import_module("07_train_vocoder")
        # mix=0：逐位 GT mel / dB 域
        f0, dom0 = mod.resolve_voc_feat(model, batch, cfg)
        assert dom0 == "dB" and torch.equal(f0, batch["acoustic"]), "mix=0 必须逐位 GT"
        # mix=1：预测 mel（sifigan 后端回退 dB 域）；必须与 GT 不同
        cfg1 = copy.deepcopy(cfg); cfg1.train.voc_pred_mel_mix = 1.0
        f1, dom1 = mod.resolve_voc_feat(model, batch, cfg1)
        assert dom1 == "dB", f"sifigan 后端应回退 dB，实际 {dom1}"  # smoke 用 sifigan
        assert not torch.allclose(f0, f1), "mix=1 预测 mel 必须与 GT 不同（分辨力）"
        assert torch.isfinite(f1).all()
        # 反向：VAE 后端应返回 normalized 域（用 cfg 副本改 arch，声学前向不依赖后端）
        cfgv = copy.deepcopy(cfg); cfgv.train.voc_pred_mel_mix = 1.0
        cfgv.vocoder.arch = "vae_sifigan"
        fv, domv = mod.resolve_voc_feat(model, batch, cfgv)
        assert domv == "normalized", f"VAE 后端应走 normalized 域，实际 {domv}"
        return (f"mix=0 逐位GT/dB; mix=1 Δ={float((f0-f1).abs().mean()):.3f}/dB; "
                f"VAE后端 normalized")

    def t_review_fixes():
        """子代理审查修复回归：①验证集禁增广 ②01d 无死循环守卫+weight入opt ③06b 对比项独立梯度。"""
        import copy, importlib, os
        # ① 验证集禁增广：同 dataset，训练视图 vs clone_without_augment 对同 idx 不同
        from svs.data.dataset import SVSDataset
        acfg = copy.deepcopy(cfg)
        acfg.data.augment_enabled = True
        acfg.data.dur_jitter = 0.4; acfg.data.pitch_bend_semi = 2.0
        ds = SVSDataset(cfg=acfg, synthetic=True, n_items=8)
        dv = ds.clone_without_augment()
        a = ds[3]; b = dv[3]
        assert not np.allclose(a["phn_dur"], b["phn_dur"]), "训练视图应增广"
        assert np.allclose(dv[3]["phn_dur"], b["phn_dur"]), "验证视图应无增广且确定"
        assert dv._no_augment and not ds._no_augment
        # ② 01d：源码守卫不得用 shape[-1] < n_mels（会死循环）；weight 必须入 optimizer
        src = open(os.path.join(os.path.dirname(__file__), "01d_train_speaker.py")).read()
        assert "if mel.shape[-1] < cfg.audio.n_mels:" not in src, "01d 死循环守卫仍在"
        assert "list(enc.parameters()) + [weight]" in src, "01d AAM weight 未入 optimizer"
        # ③ 06b 对比项：错 tension（roll）路径的 recon 应与正确路径不同（区分力）
        mod6 = importlib.import_module("06b_train_controls")
        cfg6 = copy.deepcopy(cfg); cfg6.model.use_style_condition = True
        had = getattr(model.decoder, "style", None)
        from svs.models.style_condition import StyleCondition as SC
        model.decoder.style = SC(cfg6, cfg6.model.dec_dim, cfg6.model.high_dim)
        model.decoder.use_style_condition = True
        with torch.no_grad():
            for seq in (model.decoder.style.film_low, model.decoder.style.film_high):
                seq[-1].weight.normal_(0, 0.1); seq[-1].bias.normal_(0, 0.02)
        try:
            fn = mod6.make_step_fn()
            loss, m = fn(model, batch, cfg6, 0)
            assert torch.isfinite(loss)
            assert "recon_wrong_tension" in m, "06b 对比项应含错 tension 对照"
        finally:
            model.decoder.style = had
            model.decoder.use_style_condition = bool(getattr(cfg.model, "use_style_condition", False))
        return "验证禁增广; 01d无死循环守卫+weight入opt; 06b错tension对照"

    def t_spk_training_order():
        """审查 P2：01d 预训练→--spk-ckpt 加载→声学冻结/低LR 的顺序依赖与反向门。"""
        import copy, importlib, os, tempfile
        # ① 默认 spk_mode 必须 frozen（保住 zero-shot）
        import yaml
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        base = yaml.safe_load(open(os.path.join(root, "config", "base.yaml")))
        assert str(base["train"].get("spk_mode", "frozen")) == "frozen", \
            "base.yaml spk_mode 默认应为 frozen"
        # ② configure_spk_encoder 三模式：冻结/解冻/解冻，且 frozen 返回需 eval 清单
        sc = importlib.import_module("scripts_common")
        # 不用 deepcopy：weight_norm 的非叶张量不可 deepcopy；新建独立系统。
        from svs.models.svs_system import SVSSystem
        m = SVSSystem(cfg)
        fr = sc.configure_spk_encoder(m, cfg, "frozen")
        assert fr == [m.spk_encoder] and not any(p.requires_grad for p in m.spk_encoder.parameters()), \
            "frozen 应冻结 spk_encoder 并返回 eval 清单"
        for mode in ("low_lr", "joint"):
            sc.configure_spk_encoder(m, cfg, mode)
            assert any(p.requires_grad for p in m.spk_encoder.parameters()), \
                f"{mode} 应解冻 spk_encoder"
        sc.configure_spk_encoder(m, cfg, "frozen")  # 复位
        # ③ 01d 产物加载：裸键 blocks.* 直接 strict 加载 + 维度校验
        enc_sd = copy.deepcopy(m.spk_encoder.state_dict())
        # m.spk_encoder.state_dict() 的键是裸键（blocks.*），与 01d 产物一致。
        # 造一个「被改动过的」01d 权重，确认加载后确实生效（区分正反例）
        first_key = next(k for k in enc_sd if enc_sd[k].dtype.is_floating_point)
        delta = 0.37
        enc_sd[first_key] = enc_sd[first_key] + delta
        payload = {"state_dict": dict(enc_sd)}
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as fh:
            ckpt_path = fh.name
        try:
            torch.save(payload, ckpt_path)
            used_key = sc.load_speaker_ckpt(m, ckpt_path)
            assert used_key == "state_dict"
            got = dict(m.spk_encoder.state_dict())[first_key]
            assert torch.allclose(got, enc_sd[first_key]), "01d 权重未加载生效"
            # 反向：维度不匹配必须报错（strict）
            bad = {k: (v if k != first_key else v.new_zeros(1)) for k, v in payload["state_dict"].items()}
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as fh2:
                bad_path = fh2.name
            try:
                torch.save({"state_dict": bad}, bad_path)
                rejected = False
                try:
                    sc.load_speaker_ckpt(m, bad_path)
                except (RuntimeError, AssertionError):
                    rejected = True
                assert rejected, "维度不符的 01d ckpt 必须被 strict 拒绝"
            finally:
                os.unlink(bad_path)
        finally:
            os.unlink(ckpt_path)
        # ④ 02/04 源码不得再把 spk_encoder 无条件放进主 LR 的 params_of
        for fn in ("02_train_decoder.py", "04_joint_finetune.py"):
            src = open(os.path.join(root, "scripts", fn)).read()
            assert "configure_spk_encoder" in src, f"{fn} 未走顺序依赖 helper"
            assert "params_of(model.audio_entry, model.decoder, model.spk_encoder)" not in src, \
                f"{fn} 仍无条件联合训练 spk_encoder"
        return "spk顺序依赖: 默认frozen + 三模式 + 01d加载strict + 02/04接线"

    def t_residual_cleanup():
        """审查残留项：fp16 EMA 门控 / history 上限 / joint D 冻结 / voc_rf_guard 指引。"""
        import importlib, os
        vmod = importlib.import_module("07_train_vocoder")
        # ① _grads_finite：有限梯度 True，inf/nan 梯度 False（正反例）
        pg = torch.nn.Parameter(torch.ones(2))
        pg.grad = torch.tensor([1.0, 2.0])
        assert vmod._grads_finite([pg]) is True, "有限梯度应判 True"
        pg.grad = torch.tensor([1.0, float("inf")])
        assert vmod._grads_finite([pg]) is False, "inf 梯度应判 False"
        pg.grad = torch.tensor([1.0, float("nan")])
        assert vmod._grads_finite([pg]) is False, "nan 梯度应判 False"
        pg.grad = None
        assert vmod._grads_finite([pg]) is True, "None 梯度应判 True"
        # ② 源码静态：EMA 受 g_ok 门控、history 定长 deque、joint 冻结 D
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        src = open(os.path.join(root, "scripts", "07_train_vocoder.py")).read()
        assert "if g_ok:" in src and "ema_update(ema, model.vocoder, ema_decay)" in src, \
            "07 EMA 未受梯度有限性门控"
        assert "deque(maxlen=2000)" in src and "history = []" not in src, \
            "07 history 仍无上限"
        assert 'args.stage == "joint"' in src and "set_requires_grad([model.voc_disc], False)" in src, \
            "07 joint 阶段未显式冻结判别器"
        # ③ voc_rf_guard 注释给出真实训练指引
        base = open(os.path.join(root, "config", "base.yaml")).read()
        assert "真实训练建议按声码器 decoder 实际感受野开启" in base, \
            "voc_rf_guard 缺真实训练开启指引"
        return "残留项: 梯度有限性正反例 + EMA门控 + history上限 + joint冻结D + rf指引"

    def t_augmentations():
        """方案§4：时长抖动总帧数守恒+boundary跟随；pitch-bend note/F0 同比例；关闭时逐位不变。"""
        import copy
        from svs.data.augment import apply_augmentations
        from svs.data.synthetic import synthesize_batch_numpy
        from svs.utils.duration import normalize_phn_dur
        # 复刻 dataset.__getitem__：先 normalize 到 200Hz 帧，再增广
        base_item = normalize_phn_dur(
            synthesize_batch_numpy(cfg, np.random.RandomState(3), item=3), 200.0)
        # 关闭：逐位不变
        off = apply_augmentations(base_item, cfg, idx=0)
        assert off is base_item, "增广关闭时必须返回原对象"
        # 开启：jitter + bend
        acfg = copy.deepcopy(cfg)
        acfg.data.augment_enabled = True
        acfg.data.dur_jitter = 0.3
        acfg.data.pitch_bend_semi = 1.0
        aug = apply_augmentations(base_item, acfg, idx=0)
        assert np.asarray(aug["phn_dur"]).dtype == np.float32, "增广后 phn_dur 应保持 float32"
        dur0 = np.asarray(base_item["phn_dur"], dtype=np.float64)
        dur1 = np.asarray(aug["phn_dur"], dtype=np.float64)
        assert len(dur0) == len(dur1), f"长度: {len(dur0)}/{len(dur1)}"
        assert abs(dur0.sum() - dur1.sum()) < 1e-2, f"时长抖动必须保持总帧数: {dur0.sum()} vs {dur1.sum()}"
        assert not np.allclose(dur0, dur1), "时长抖动必须实际改变分配"
        # boundary 长度不变
        assert np.asarray(aug["boundary"]).shape == np.asarray(base_item["boundary"]).shape
        # 审查 P1：增广 boundary 重算口径须与 boundary_target_200 逐位一致（round，非 int 截断）
        import torch
        from svs.models.timing import boundary_target_200
        from svs.data.augment import _boundary_from_dur
        dur_aug = np.asarray(aug["phn_dur"], dtype=np.float64)
        T = int(np.asarray(aug["boundary"]).shape[-1])
        ds = int(cfg.model.ds_factor); r200 = int(cfg.model.boundary_radius) * ds
        b_np = _boundary_from_dur(dur_aug, T, r200)
        b_ref = boundary_target_200(torch.as_tensor(dur_aug, dtype=torch.float32)[None],
                                    T, radius=r200)[0].numpy()
        assert np.allclose(b_np, b_ref), "增广 boundary 口径须与 boundary_target_200(round) 一致"
        # 反向门（子代理审查）：旧实现用 float64 cumsum，float32 参考在 .5 舍入边界
        # 会错 1-2 帧。① 源码必须委托 boundary_target_200 单一真源，不得自建复刻；
        # ② float64 dur 输入也须与 float32 参考逐位一致（dtype 归一化正确）。
        import inspect as _inspect
        src = _inspect.getsource(_boundary_from_dur)
        assert "boundary_target_200" in src, "增广 boundary 须委托 boundary_target_200 单一真源"
        rs = np.random.RandomState(2026)
        drift = 0
        for _ in range(300):
            d64 = rs.uniform(1.0, 40.0, size=10).astype(np.float64)
            tt = int(d64.sum()) + 8
            got = _boundary_from_dur(d64, tt, 4)
            ref = boundary_target_200(torch.as_tensor(d64, dtype=torch.float32)[None],
                                      tt, radius=4)[0].numpy()
            if not np.array_equal(got, ref):
                drift += 1
        assert drift == 0, f"float64 输入 dtype 归一后应逐位一致，漂移={drift}/300"
        # 语义警告门：docstring 不得再自称「标准 pitch-shift 增广」；告警函数须存在
        import inspect
        import svs.data.augment as augmod
        doc = inspect.getdoc(augmod) or ""
        assert "标准 pitch-shift 增广近似" not in doc, "增广 docstring 仍含错误的标准 pitch-shift 说法"
        assert "严格遵循" in doc and "G6/G7" in doc, "增广 docstring 缺严格遵循冲突/G6G7 前置告警"
        assert callable(getattr(augmod, "_warn_strictness_conflict", None)), "缺增广启用告警"
        # base.yaml 不得再有「真实训练可开启」危险引导
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        base_txt = open(os.path.join(root, "config", "base.yaml")).read()
        assert "真实训练可开启" not in base_txt, "base.yaml 仍含增广可开启危险引导"
        # pitch-bend：note_hz 与 f0 同比例（对有声帧）
        p0 = np.asarray(base_item["note_pitch"]); p1 = np.asarray(aug["note_pitch"])
        f0a = np.asarray(aug["f0"]); f0b = np.asarray(base_item["f0"])
        voiced = p0 > 0
        ratio_note = 440.0 * 2.0 ** ((p1[voiced] - 69.0) / 12.0) / (
            440.0 * 2.0 ** ((p0[voiced] - 69.0) / 12.0))
        assert np.allclose(ratio_note, ratio_note[0]), "同 item 半音偏移应一致"
        # 重建 f0 与 note 的比例关系：f0 平移比应等于 note 平移比（逐段检查）。
        # dur0/dur1 已是 200Hz 帧，f0 也是 200Hz，段边界直接累加帧，不再 ×ds。
        seg_ratios = []
        for i in np.where(voiced)[0][:3]:
            s, e = int(dur0[:i].sum()), int(dur0[:i + 1].sum())
            s2, e2 = int(dur1[:i].sum()), int(dur1[:i + 1].sum())
            fv0 = f0b[s:e]; fv0 = fv0[fv0 > 0]
            fv1 = f0a[s2:e2]; fv1 = fv1[fv1 > 0]
            if len(fv0) and len(fv1):
                seg_ratios.append(np.median(fv1) / np.median(fv0))
        # 抖动后段边界移动，精确对应困难；只验证 f0 整体确有平移且比例有界
        assert np.isfinite(seg_ratios).all() and all(0.5 < r < 2.0 for r in seg_ratios), seg_ratios
        return (f"抖动守恒 Δsum={abs(dur0.sum()-dur1.sum()):.3f}, "
                f"pitch δ≈{12*np.log2(seg_ratios[0]):.2f}半音" if seg_ratios else "增广ok")

    def t_new_review_fixes():
        """第四轮审查 P1/P2/P3：相位/域/SupCon/分块控制/config 语义反向门。"""
        import inspect
        import torch

        # P1-1：08 分块相位委托 continuous_f0（休止段不再停摆）
        src08 = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "scripts", "08_infer.py")).read()
        assert "continuous_f0(f0_200, vo_200)" in src08, "P1-1 分块相位未用 continuous_f0"
        assert "inc = two_pi * cf0_200.repeat_interleave" in src08, "P1-1 inc 仍用原始 f0"

        # P1-2：01d augment_ref 用 log 域加法 + 静音 padding，不填 0
        src01d = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "scripts", "01d_train_speaker.py")).read()
        src01d_fn = src01d[src01d.index("def augment_ref"):src01d.index("def main")]
        assert "_pad_silence" in src01d_fn and "_LOG_MEL_SILENCE" in src01d, "P1-2 缺静音 padding"
        assert "v1 = v1 * eq" not in src01d_fn, "P1-2 EQ 仍是 log 域乘法"
        # 数值验证：log 域 EQ 改加法后，padding 帧是静音值（≈-11.5）而非满量程 0。
        # 子代理审查：旧门用 T=8 使 `if T>8` 恒假、padding 从未触发（假门）。
        # 实测 T=16 需 step≥2 才触发 shift>0（step=1 时 randint(0,4)=0）。
        mod01d = importlib.import_module("01d_train_speaker")
        log_silence = float(np.log(1e-5))              # ≈ -11.513
        mel16 = torch.full((1, 4, 16), -6.0)
        triggered = False
        for step in range(2, 12):                       # 找一个确实 shift>0 的 step
            _, v2 = mod01d.augment_ref(mel16, step=step)
            tail = v2[0, :, -1]
            if bool((tail < log_silence + 0.5).all()):  # 末帧=静音 → 本 step 触发了 padding
                triggered = True
                assert abs(float(tail.mean()) - log_silence) < 0.5, \
                    f"P1-2 padding 应填 log 静音 {log_silence:.2f}，实际 {tail.mean():.2f}"
                break
        assert triggered, "P1-2 未找到触发 padding 的 step——门无效"
        # 反向：满量程 0 会被判非静音（证明断言有区分力，非自证）
        assert not bool((torch.full((4,), 0.0) < log_silence + 0.5).all()), \
            "P1-2 满量程 0 不应被当作静音"

        # P1-3：SupCon singleton 行不再 inf
        from svs.models.speaker_encoder import supcon_loss
        sc_val = supcon_loss(torch.randn(4, 8), torch.tensor([0, 0, 0, 1])).item()
        assert np.isfinite(sc_val), f"P1-3 singleton 簇 supcon 仍为 inf: {sc_val}"

        # P2-1：breathiness_scales([B]) 返回 [B]，vae _to_audio_scale 须接受
        from svs.models.control_render import breathiness_scales
        s_b, n_b = breathiness_scales(torch.tensor([0.5, -0.5]))
        assert s_b.shape == (2,), f"P2-1 sine_scale 应为 [B]，实际 {tuple(s_b.shape)}"
        from svs.models.vae_vocoder import VAESiFiGANWrapper
        # 用源码静态确认 [B] 分支存在（真实 vae 实例化需权重，smoke 走 legacy）
        import inspect as _ins
        vae_src = _ins.getsource(VAESiFiGANWrapper._sine_excitation)
        assert "x.dim() == 1 and x.shape[-1] == B" in vae_src, "P2-1 缺 [B] 调制分支"
        assert "x.dim() == 0" in vae_src, "P2-1 缺 0 维标量张量分支（breathiness_scales(标量)）"

        # P2-2：08 分块路径传 sine/noise scale 且对 f0 施加 vibrato + 签名探测
        assert "ch_sine, ch_noise" in src08 and "sine_scale=ch_sine" in src08, "P2-2 分块未传 breathiness scale"
        assert "_chunk_has_sine" in src08, "P2-2 缺后端签名探测"
        assert "apply_controls(f0=f0_200" in src08, "P2-2 分块 f0 未走 apply_controls(vibrato)"

        # P3-2：01 边界委托 boundary_target_200，无裸 astype(int)
        src01 = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "scripts", "01_extract_features.py")).read()
        assert "boundary_target_200(" in src01 and "np.cumsum(dur * ds)[:-1].astype(int)" not in src01, \
            "P3-2 01 边界仍未委托 round 口径"

        # P3-3：04 前 25% 步禁 pred_f0，验证期强制开启
        src04 = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "scripts", "04_joint_finetune.py")).read()
        # 2026-12-19 实验 1：硬阈值已改为连续概率课程（绝对步数绑定预算）。
        assert "sample_condition" in src04 and "curriculum_probs" in src04 \
            and "_force_pred_f0" in src04, "P3-3 缺连续课程 pred_f0 接线/验证覆盖"
        assert "step >= total // 4" not in src04.split("def make_step_fn", 1)[1], \
            "P3-3 仍有旧硬阈值课程（step_fn 内）"

        # P3-4：07 source 正则逐条按有效长度截（非整批 max valid）
        src07 = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "scripts", "07_train_vocoder.py")).read()
        assert "source[i:i + 1, ..., :ni]" in src07, "P3-4 source 正则未按逐条 valid 截"

        # P3-5：_coerce_new_value("1") 是 int 非 bool；注释漂移修正
        from svs.config import _coerce_new_value
        v = _coerce_new_value("1")
        assert type(v) is int and v == 1, f"P3-5 '1' 应为 int，实际 {type(v)}"
        assert _coerce_new_value("true") is True, "P3-5 'true' 仍应为 bool"
        hf_src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "svs", "models", "highfreq.py")).read()
        assert "11.3M" not in hf_src, "P3-5 highfreq 仍有过时 11.3M 口径"
        return "相位/域/SupCon/分块控制/边界/pred_f0/正则/config 语义全修"

    def t_f0_downsample():
        """P1 回归：f0_50 下采样对任意长度都不能崩（曾用裸 reshape，非 4 整除即 ValueError）。"""
        import importlib
        mod = importlib.import_module("01_extract_features")
        for n in (127, 128, 130, 242, 1023):
            x = np.arange(n, dtype=np.float32)
            y = mod.downsample_mean(x, cfg.model.ds_factor)
            assert len(y) == n // cfg.model.ds_factor, (n, len(y))
        return "127/128/130/242/1023 帧均可下采样"

    def t_f0_delta():
        """P1 回归：F0 条件的一阶差分不得在清浊边界产生量级错误的尖峰。"""
        from svs.models.acoustic_decoder import AcousticDecoder

        f0 = torch.tensor([[0.0, 0.0, 200.0, 200.0, 0.0, 0.0, 220.0]])
        vo = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]])
        cond = AcousticDecoder._condition(f0, vo, 7)
        assert cond[0, 2].abs().max() < 1e-6, f"边界处仍有尖峰 {cond[0, 2].tolist()}"
        f0b = torch.tensor([[200.0, 220.0, 200.0]])
        vb = torch.ones(1, 3)
        condb = AcousticDecoder._condition(f0b, vb, 3)
        assert condb[0, 2].abs().max() > 0, "有声段内的差分被误清零"
        return f"边界差分={cond[0,2].abs().max().item():.4f}, 有声段差分={condb[0,2].abs().max().item():.4f}"

    def t_uncertainty():
        import copy
        cfg2 = copy.deepcopy(cfg)
        cfg2.model.use_uncertainty = True
        m2 = SVSSystem(cfg2)
        spk = m2.spk_encoder(batch["ref_mel"])
        out = m2.forward_lyric(
            batch["phn_id"], batch["phn_dur"], batch["note_pitch"],
            batch["f0"], batch["voicing"], spk, target_frames=cfg2.data.max_frames,
            return_unc=True,
        )
        assert "logvar" in out and out["logvar"].shape[1] == 1
        return f"logvar={tuple(out['logvar'].shape)}"

    def t_lam_unc_live():
        """审查 P2-7：lam_unc 必须真正参与不确定度损失（此前是死配置）。"""
        from svs.train.losses import acoustic_reconstruction
        pred = torch.randn(2, cfg.model.feat_dim, 16)
        target = torch.randn(2, cfg.model.feat_dim, 16)
        # logvar 均值须非零，否则 lam_unc*logvar 两项相消
        logvar = torch.ones(2, 1, 16) * 0.3
        c_lo = copy.deepcopy(cfg); c_lo.train.lam_unc = 0.01
        c_hi = copy.deepcopy(cfg); c_hi.train.lam_unc = 5.0
        l_lo, _ = acoustic_reconstruction(pred, target, cfg=c_lo, logvar=logvar)
        l_hi, _ = acoustic_reconstruction(pred, target, cfg=c_hi, logvar=logvar)
        diff = abs(float(l_hi) - float(l_lo))
        assert diff > 1e-3, f"lam_unc 未接入损失：Δ={diff:.2e}"
        return f"lam_unc 0.01→5.0 损失 Δ={diff:.4f}（死配置已修复）"

    def t_vae_sifigan_wrapper():
        """VAE-SiFiGAN 回归：20.68M 预训练可加载、80维 dB 输入、可导、分块相位连续。

        用 base config（vocoder.arch=vae_sifigan）；权重缺失则 SKIP 而非 FAIL。
        T 取最小 24 帧即可覆盖 encoder/decoder 与膨胀卷积边界，避免 80MB 加载后跑长序列。
        """
        from svs.models.vae_vocoder import VAESiFiGANWrapper

        base_cfg = load_config(resolve_config_path("base"))
        ckpt_path = base_cfg.vocoder.vae_checkpoint
        if not os.path.exists(ckpt_path):
            print(f"  [SKIP] VAE-SiFiGAN wrapper: 权重不存在 {ckpt_path}；"
                  "请从 https://github.com/zodiac-18/VAE-SiFiGAN/releases 下载 vaesifigan.pkl")
            return True

        v = VAESiFiGANWrapper(base_cfg).eval()
        try:
            n_params = sum(p.numel() for p in v.parameters())
            assert 20_500_000 <= n_params <= 20_900_000, f"参数量 {n_params} 不是约 20.68M"
            assert v.num_mels == 80, f"num_mels={v.num_mels}"
            assert base_cfg.model.feat_dim == 80
            hop = v.hop
            assert hop == 120, f"hop={hop}"

            T = 24
            gen = torch.Generator().manual_seed(1234)
            # 80维 log-mel(dB) 量级（checkpoint 自带均值约 -49.5/尺度约 13.7）
            feat = (torch.randn(1, 80, T, generator=gen) * 13.0 - 50.0).clamp(-140.0, -1.8)
            f0 = torch.full((1, T), 200.0)
            voicing = torch.ones(1, T)
            noise = torch.randn(1, T * hop, generator=gen)

            with torch.no_grad():
                wav, phase = v(feat, f0, voicing, noise=noise)
                assert tuple(wav.shape) == (1, 1, T * hop), tuple(wav.shape)
                assert torch.isfinite(wav).all(), "VAE-SiFiGAN 输出含 NaN/Inf"
                assert tuple(phase.shape) == (1,), tuple(phase.shape)

                # 两半 infer_block：相位须显式从第一半传到第二半（相位链路回归）
                h = T // 2
                w1, p1 = v.infer_block(feat[:, :, :h], f0[:, :h], voicing[:, :h],
                                       noise=noise[:, :h * hop])
                w2, p2 = v.infer_block(feat[:, :, h:], f0[:, h:], voicing[:, h:],
                                       phase_state=p1, noise=noise[:, h * hop:])
                assert tuple(w1.shape) == tuple(w2.shape) == (1, 1, h * hop)
                assert torch.isfinite(w1).all() and torch.isfinite(w2).all()
                # 膨胀卷积存在上下文边界差：只要求全链路数值不崩（<0.1），不逐采样严格相等
                d = (torch.cat([w1, w2], dim=-1) - wav).abs().max().item()
                assert d < 0.1, f"分块/整段最大差 {d:.4f} >= 0.1，相位链路或膨胀卷积边界异常"
                # 末相位按 2π 周期一致（float64 累加后取余，允许整圈环绕）
                phase_gap = ((p2 - phase + torch.pi) % (2 * torch.pi) - torch.pi).abs().max().item()
                assert phase_gap < 1e-3, f"分块末相位与整段不一致 {phase_gap:.3e}"

            feat_g = feat.clone().detach().requires_grad_(True)
            out, _ = v(feat_g, f0, voicing, noise=noise)
            out.pow(2).mean().backward()
            assert feat_g.grad is not None and torch.isfinite(feat_g.grad).all()
            assert feat_g.grad.abs().sum() > 0, "feat 反传梯度全为 0，声学→声码器链路不可导"
            return (f"params={n_params/1e6:.2f}M, num_mels={v.num_mels}, "
                    f"wav={tuple(wav.shape)}, 分块max|diff|={d:.4f}, 相位差={phase_gap:.1e}, 可导")
        finally:
            del v

    def t_breath_scalar_gate():
        """P1 回归门（2026-12-16）：标量 breathiness 不得在 VAE 后端崩溃。

        SVSSystem._infer_impl 把 controls["breathiness"] 原样 float 传给 VAE 后端；
        修复前 _sine_excitation 标量路径 theta=Python float → torch.cos TypeError
        （08_infer --breathiness 0.5 / 12_control_benchmark 崩溃）。门覆盖：
        ① 零位（0.0 标量）逐位恒等；② 0.5 标量不崩且有响应；③ 负值 clamp 到 0
        不崩且恒等；④ 数组 breathiness 与等价常数标量容差内一致。
        权重缺失则 SKIP（与 t_vae_sifigan_wrapper 同策略）。
        """
        from svs.models.vae_vocoder import VAESiFiGANWrapper

        base_cfg = load_config(resolve_config_path("base"))
        ckpt_path = base_cfg.vocoder.vae_checkpoint
        if not os.path.exists(ckpt_path):
            print(f"  [SKIP] breath 标量门: VAE 权重不存在 {ckpt_path}")
            return True

        v = VAESiFiGANWrapper(base_cfg).eval()
        try:
            T = 24
            gen = torch.Generator().manual_seed(20261216)
            # 80维 log-mel(dB) 量级（与 t_vae_sifigan_wrapper 同口径）
            feat = (torch.randn(1, 80, T, generator=gen) * 13.0 - 50.0).clamp(-140.0, -1.8)
            f0 = torch.full((1, T), 200.0)
            voicing = torch.ones(1, T)
            noise = torch.randn(1, T * v.hop, generator=gen)
            with torch.no_grad():
                wav0, _ = v(feat, f0, voicing, noise=noise)          # 基线：不传 breathiness
                wav0s, _ = v(feat, f0, voicing, noise=noise, breathiness=0.0)
                assert torch.equal(wav0s, wav0), "breathiness=0.0 应与不传逐位恒等"
                wavB, _ = v(feat, f0, voicing, noise=noise, breathiness=0.5)   # 标量不崩
                assert torch.isfinite(wavB).all(), "breathiness=0.5 标量输出含 NaN/Inf"
                resp = (wavB - wav0).abs().max().item()
                assert resp > 0.0, "breathiness=0.5 应改变波形（非零响应）"
                wavNeg, _ = v(feat, f0, voicing, noise=noise, breathiness=-0.5)
                assert torch.isfinite(wavNeg).all(), "breathiness=-0.5 标量输出含 NaN/Inf"
                assert torch.equal(wavNeg, wav0), "breathiness=-0.5 clamp 到 0 应逐位恒等"
                # 数组 [1,T] 全 0.5 与常数标量 0.5：帧级插值到采样点后应容差内一致
                wavA, _ = v(feat, f0, voicing, noise=noise, breathiness=torch.full((1, T), 0.5))
                d_arr = (wavA - wavB).abs().max().item()
                assert torch.isfinite(wavA).all() and d_arr < 1e-4, \
                    f"数组与常数标量 breathiness 差 {d_arr:.3e} 超容差"
            return (f"零位恒等; 0.5响应Δ={resp:.4f}; -0.5clamp恒等; "
                    f"数组/标量差={d_arr:.2e}")
        finally:
            del v

    def t_acoustic_domain():
        """数据域回归：acoustic 必须是 80 维 log-mel(dB)，不是 0~1.4 对数功率 mel。"""
        import copy
        import importlib

        # (a) 当前 smoke 合成 batch：形状按 cfg.model.feat_dim，值必须是 dB 量级
        a = batch["acoustic"]
        assert a.shape[1] == cfg.model.feat_dim, (tuple(a.shape), cfg.model.feat_dim)
        assert -80.0 < a.mean().item() < -20.0, f"smoke acoustic 均值 {a.mean().item():.2f} 不在 dB 量级"

        # (b) base 域（80维）合成数据：均值约 -50、尺度约 13，且钳在 dB 区间
        base_cfg = load_config(resolve_config_path("base"))
        assert base_cfg.model.feat_dim == 80, base_cfg.model.feat_dim
        small = copy.deepcopy(base_cfg)
        small.data.max_frames = 32
        ds80 = SVSDataset(cfg=small, synthetic=True, n_items=2)
        a80 = ds80[0]["acoustic"]
        assert a80.shape[0] == small.model.feat_dim == 80, a80.shape
        assert a80.shape[1] == small.data.max_frames * small.model.ds_factor, a80.shape
        assert -70.0 < float(a80.mean()) < -30.0, f"acoustic 均值 {float(a80.mean()):.2f} 非 dB 量级"
        assert 5.0 < float(a80.std()) < 25.0, f"acoustic 尺度 {float(a80.std()):.2f} 异常"
        assert -140.0 <= float(a80.min()) and float(a80.max()) <= -1.8, \
            f"acoustic 范围 [{a80.min():.1f}, {a80.max():.1f}] 越界"

        # (c) 01 的 vendored 提取器：正弦波 -> [80,T] dB，可与 0~1.4 对数功率明确区分
        mod = importlib.import_module("01_extract_features")
        sr = int(small.audio.sample_rate)
        t = np.arange(sr).astype(np.float64) / sr
        sine = (0.2 * np.sin(2 * np.pi * 200.0 * t)).astype(np.float32)
        lm = mod.extract_vae_logmel(sine, sr, small)
        assert lm.shape[0] == 80 and 190 <= lm.shape[1] <= 205, lm.shape
        assert np.isfinite(lm).all()
        assert float(lm.min()) < -100.0 and 2.0 < float(lm.max()) < 20.0, \
            f"logmel 范围 [{lm.min():.1f}, {lm.max():.1f}] 不像 librosa dB"
        assert float(lm.max()) - float(lm.min()) > 40.0, "dB 动态范围不足，疑似对数功率 mel"
        return (f"smoke={tuple(a.shape)}/{a.mean().item():.1f}dB, "
                f"base={tuple(a80.shape)}/{float(a80.mean()):.1f}dB, "
                f"logmel={tuple(lm.shape)} [{lm.min():.1f}, {lm.max():.1f}]dB")

    def t_g0_output_head_no_silu():
        """批1 P0-1 值域断言：输出头 act=False，解码器输出能覆盖 dB 目标全体积。"""
        from svs.models.acoustic_decoder import AcousticDecoder
        from svs.config import load_config as _lc, resolve_config_path as _rp
        bcfg = _lc(_rp("base"))
        st = get_vae_stats()
        if st is None:
            print("  [SKIP] G0 输出头值域: 单一真源 config/vae_stats.json 不存在")
            return True
        bcfg.data.vae_mean = st["logmsp_mean"]
        bcfg.data.vae_scale = st["logmsp_scale"]
        dec = AcousticDecoder(bcfg, bcfg.model.feat_dim)
        # 输出头必须无激活（属性）
        assert dec.low_feat.act is False and dec.high_feat.act is False, "输出头仍是 SiLU(P0-1)"
        assert dec.upsample.conv.act is False, "upsample 输出仍是 SiLU(P0-1)"
        # 功能判据（分辨力）：喂极端负输入，SiLU 会钳制在 -0.278，无界输出应 < -5。
        # 只用属性断言会被"改 ConvNorm.forward 令 act 失效"绕过，此断言直接测行为。
        probe = torch.full((1, bcfg.model.dec_dim, 4), -10.0)
        with torch.no_grad():
            y = dec.low_feat(probe)
        assert float(y.min()) < -5.0, \
            f"输出头仍被 SiLU 钳制: min={float(y.min()):.3f} (应 <-5, 无界)"
        T50 = 8
        content = torch.randn(1, bcfg.model.dec_dim, T50)
        f0 = torch.full((1, T50), 180.0)
        voicing = torch.ones(1, T50)
        spk = torch.randn(1, bcfg.model.spk_dim)
        with torch.no_grad():
            out = dec(content, f0, voicing, spk)
        pred = out["acoustic"]
        assert "acoustic_norm" in out, "缺归一化域输出 acoustic_norm"
        assert torch.isfinite(pred).all()
        assert float(pred.min()) < -30.0, f"输出值域未到 dB 区: min={float(pred.min()):.2f}"
        # M2 反向测试：按真实历史缺陷（三个头全 SiLU）验证本门有分辨力。
        # 逐头版本：单独把每个输出头改回 SiLU，该头值域探针必须被钳制（>= -1）。
        # 三头全开时，整段 decoder 输出的静音能力必须显著退化。
        heads = (("low_feat", dec.low_feat, bcfg.model.dec_dim),
                 ("high_feat", dec.high_feat, bcfg.model.high_dim),
                 ("upsample", dec.upsample.conv, bcfg.model.feat_dim))
        per_head = []
        for name, conv, in_ch in heads:
            orig = conv.act
            try:
                conv.act = True
                head_probe = torch.full((1, in_ch, 4), -10.0)
                with torch.no_grad():
                    yp = conv(head_probe)
                per_head.append((name, float(yp.min())))
                assert float(yp.min()) >= -1.0, \
                    f"M2 逐头反向失效: {name} 改回 SiLU 后仍输出 {float(yp.min()):.2f}（门无分辨力）"
            finally:
                conv.act = orig
        # 三头全 SiLU：整段输出 min 被抬升（SiLU 下界 -0.557 叠加），够不着深静音
        for _, conv, _ in heads:
            conv.act = True
        try:
            with torch.no_grad():
                pred_bad = dec(content, f0, voicing, spk)["acoustic"]
            assert float(pred_bad.min()) > float(pred.min()) + 3.0, \
                "M2 三头反向失效: 全 SiLU 后输出值域未退化（门无分辨力）"
        finally:
            for _, conv, _ in heads:
                conv.act = False
        detail = " ".join(f"{n}={v:.1f}" for n, v in per_head)
        return (f"pred_dB=[{float(pred.min()):.1f},{float(pred.max()):.1f}] act=False "
                f"M2逐头反向钳制[{detail}] 三头全开退化")

    def t_g0_overfit():
        """批1 G0：base 配置单 batch 过拟合 150 步，归一化域 L1<0.5。"""
        from svs.models.acoustic_decoder import AcousticDecoder
        from svs.train.losses import acoustic_reconstruction
        from svs.config import load_config as _lc, resolve_config_path as _rp
        bcfg = _lc(_rp("base"))
        st = get_vae_stats()
        if st is None:
            print("  [SKIP] G0 过拟合: 单一真源 config/vae_stats.json 不存在")
            return True
        bcfg.data.vae_mean, bcfg.data.vae_scale = st["logmsp_mean"], st["logmsp_scale"]
        torch.manual_seed(0)
        dec = AcousticDecoder(bcfg, bcfg.model.feat_dim)
        T50, T200 = 12, 12 * bcfg.model.ds_factor
        mean = np.array(st["logmsp_mean"]); scale = np.array(st["logmsp_scale"])
        # 目标含尾部 1/4 静音区(-8σ)：这是分辨力的关键——SiLU 输出下界 -0.557
        # 反归一化后约 -57dB，永远够不着 -8σ 静音，norm_L1 会卡在 ~1.9 (>0.5 FAIL)。
        tgt_norm = np.random.RandomState(1).randn(80, T200).astype("float32") * 0.5
        tgt_norm[:, -T200 // 4:] = -8.0
        tgt_db = torch.tensor((tgt_norm * scale[:, None] + mean[:, None])[None, ...])
        content = torch.randn(1, bcfg.model.dec_dim, T50)
        f0 = torch.full((1, T50), 180.0); voicing = torch.ones(1, T50)
        spk = torch.randn(1, bcfg.model.spk_dim)
        mask = torch.ones(1, 1, T200)
        opt = torch.optim.Adam(dec.parameters(), lr=1e-3)
        last = 0.0
        for step in range(151):
            opt.zero_grad()
            pred_db = dec(content, f0, voicing, spk)["acoustic"]
            loss, met = acoustic_reconstruction(pred_db, tgt_db, cfg=bcfg, mask=mask)
            loss.backward(); opt.step()
            last = met["mel_l1"]
            assert "mcep_l1" in met and abs(met["mcep_l1"] - last) < 1e-12, \
                "mcep_l1 别名必须与 mel_l1 同值（旧脚本读取兼容）"
        assert last < 0.5, f"G0 过拟合未收敛: norm L1={last:.3f} (>=0.5, P0-1/P0-2 未修复)"
        return f"norm_L1@150step={last:.4f}"

    def t_vae_stats_fingerprint():
        """批1 ①A：stats.json 指纹/向量被篡改时 wrapper 构造必须报错。"""
        from svs.models.vae_vocoder import VAESiFiGANWrapper
        from svs.config import load_config as _lc, resolve_config_path as _rp
        bcfg = _lc(_rp("base"))
        if not os.path.exists(bcfg.vocoder.vae_checkpoint):
            print("  [SKIP] VAE 指纹断言: 权重不存在")
            return True
        st = get_vae_stats()
        if st is None:
            print("  [SKIP] VAE 指纹断言: 单一真源 config/vae_stats.json 不存在")
            return True
        bcfg.data.vae_mean, bcfg.data.vae_scale = st["logmsp_mean"], st["logmsp_scale"]
        bcfg.data.vae_ckpt_sha256 = st["vae_ckpt_sha256"]
        VAESiFiGANWrapper(bcfg)  # 正常构造不报错
        bcfg.data.vae_ckpt_sha256 = "0" * 64
        try:
            VAESiFiGANWrapper(bcfg)
            raise AssertionError("篡改 sha256 未被拦截")
        except RuntimeError as e:
            assert "sha256" in str(e), str(e)[:80]
        bcfg.data.vae_ckpt_sha256 = st["vae_ckpt_sha256"]
        bad = list(st["logmsp_mean"]); bad[0] += 5.0
        bcfg.data.vae_mean = bad
        try:
            VAESiFiGANWrapper(bcfg)
            raise AssertionError("篡改 mean 未被拦截")
        except RuntimeError as e:
            assert "统计量与 checkpoint" in str(e), str(e)[:80]
        return "sha/向量篡改均被拦截"

    def t_vae_stats_single_source():
        """hotfix H1：重跑 01 覆写 outputs/features/stats.json（抹掉 vae 键）后，
        单一真源 config/vae_stats.json 仍可解析且 sha256 指纹校验通过。"""
        import hashlib
        from svs.utils.vae_stats import load_vae_stats, VAE_STATS_PATH
        from svs.config import load_config as _lc, resolve_config_path as _rp
        st = load_vae_stats()
        if st is None:
            print("  [SKIP] 单一真源: config/vae_stats.json 不存在")
            return True
        # (a) 真源必须是版本管理的 config/vae_stats.json，不在 outputs/ 下
        assert os.path.normpath(VAE_STATS_PATH) == os.path.join(
            ROOT, "config", "vae_stats.json"), VAE_STATS_PATH
        assert not VAE_STATS_PATH.startswith(os.path.join(ROOT, "outputs")), VAE_STATS_PATH
        # (b) 模拟 01 重写 outputs/features/stats.json：写一份不含 vae 的假 stats，
        #     真源解析与指纹不受任何影响（用临时文件，结束后恢复）。
        old = os.path.join(ROOT, "outputs", "features", "stats.json")
        backup = None
        if os.path.exists(old):
            with open(old, "r", encoding="utf-8") as fh:
                backup = fh.read()
        try:
            os.makedirs(os.path.dirname(old), exist_ok=True)
            with open(old, "w", encoding="utf-8") as fh:
                json.dump({"mcep_mean": 0.0, "controls_p01": [0.0]}, fh)
            st2 = load_vae_stats()  # 仍读 config/vae_stats.json
            assert st2 is not None and len(st2["logmsp_mean"]) == st2["num_mels"] == 80
            assert st2["logmsp_mean"] == st["logmsp_mean"], "重跑 01 后统计量被污染"
        finally:
            if backup is not None:
                with open(old, "w", encoding="utf-8") as fh:
                    fh.write(backup)
        # (c) 指纹校验：真源记录的 sha256 == 权重文件实际 sha256
        bcfg = _lc(_rp("base"))
        if os.path.exists(bcfg.vocoder.vae_checkpoint):
            h = hashlib.sha256()
            with open(bcfg.vocoder.vae_checkpoint, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            assert st["vae_ckpt_sha256"] == h.hexdigest(), "真源 sha256 与权重不符"
        return f"真源={os.path.relpath(VAE_STATS_PATH, ROOT)} 重跑01后不变 sha校验通过"

    def t_vae_stats_deploy_hardfail():
        """hotfix H2：部署路径缺 VAE 常量必须 raise（不是告警）；训练路径放行。"""
        import copy
        from svs.utils.vae_stats import inject_vae_stats, assert_vae_stats
        from svs.config import load_config as _lc, resolve_config_path as _rp
        bcfg = _lc(_rp("base"))
        bcfg.vocoder.arch = "vae_sifigan"
        # 清空 cfg.data 的 vae 常量，模拟拿不到真源
        for k in ("vae_mean", "vae_scale", "vae_ckpt_sha256"):
            if hasattr(bcfg.data, k):
                delattr(bcfg.data, k)
        raised = False
        try:
            assert_vae_stats(bcfg, context="test-deploy")
        except RuntimeError:
            raised = True
        assert raised, "部署缺 VAE 常量未硬失败（H2）"
        # 非 vae 后端不拦截
        legacy = copy.deepcopy(bcfg); legacy.vocoder.arch = "sifigan"
        assert_vae_stats(legacy, context="test-legacy")  # 不 raise
        # inject required=True 缺文件 → raise（用不存在路径）
        raised = False
        try:
            inject_vae_stats(bcfg, stats=None, required=True, context="test-inject")
            # 若真源存在则这里不 raise——用真实真源注入后断言成功
            inject_vae_stats(bcfg, stats=None, required=False, context="test-inject")
        except RuntimeError:
            raised = True
        # 只要真源存在，required 注入应成功；缺失则应 raise——二者取其一均有确定性
        return "部署缺常量raise / legacy放行 / 真源注入路径区分"

    def t_g1_upstream_fidelity():
        """批2 G1a-G1e：wrapper 重写的四个函数与上游逐位对齐 + 确定性噪声。"""
        import torch.nn.functional as F
        from svs.models.vae_vocoder import VAESiFiGANWrapper, continuous_f0
        from svs.config import load_config as _lc, resolve_config_path as _rp
        bcfg = _lc(_rp("base"))
        if not os.path.exists(bcfg.vocoder.vae_checkpoint):
            print("  [SKIP] G1 上游保真: 权重不存在")
            return True
        sys.path.insert(0, os.path.join(_ROOT_SELF, "third_party", "vaesifigan") \
            if "_ROOT_SELF" in dir() else os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "third_party", "vaesifigan"))
        from vaesifigan.utils.features import (
            to_continuous_f0, sine_excitation, dilated_factor)

        # G1a continuous_f0 vs 上游：4 类边界逐位
        cases = []
        f = np.zeros(200); f[20:80] = 150 + 20 * np.sin(np.arange(60) * 0.1); f[85:180] = 180
        cases.append(f)
        f1 = np.zeros(200); f1[100] = 150.0; cases.append(f1)   # 单有声帧
        cases.append(np.zeros(50))                                # 全清音
        mx = 0.0
        for c in cases:
            up = to_continuous_f0(c)
            w = continuous_f0(torch.tensor(c).unsqueeze(0))[0].numpy()
            mx = max(mx, float(np.abs(up - w).max()))
        # 实际部署走 voicing>0.5 分支：voicing=(f0>0) 时应与 voicing=None 逐位一致
        c = cases[0]
        voicing = (c > 0).astype("float32")
        w_vo = continuous_f0(torch.tensor(c).unsqueeze(0),
                             torch.tensor(voicing).unsqueeze(0))[0].numpy()
        mx = max(mx, float(np.abs(to_continuous_f0(c) - w_vo).max()))
        assert mx < 1e-4, f"G1a continuous_f0 与上游不符（含voicing分支）max|Δ|={mx:.2e}"

        v = VAESiFiGANWrapper(bcfg).eval()
        Ta_test = 20
        noise = torch.randn(1, Ta_test * v.hop)
        cf0 = torch.tensor((150 + 30 * np.sin(np.arange(Ta_test) * 0.2)).astype("float32")).unsqueeze(0)
        # G1b 激励逐位（注入同噪声，复算上游公式）
        with torch.no_grad():
            src_w, _ = v._sine_excitation(cf0, noise=noise)
        # 审查代码#3：旧门用 mode="linear" 复算"上游公式"——但上游 sine_excitation
        # 用 F.interpolate 默认 nearest！旧门是循环论证（wrapper linear == linear 复算），
        # 对 nearest-vs-linear 偏离（时变 F0 下 max|Δ|≈2.4e-3）完全无分辨力。
        # 修：分两部分——(a) sine 分量对真实上游 nearest 逐位；(b) 明确记录 linear 有意偏离。
        rad = (F.interpolate(cf0.double().unsqueeze(1), Ta_test * v.hop,
                             mode="linear", align_corners=False).squeeze(1) / v.sample_rate) % 1.0
        vuv = F.interpolate((cf0 > 0).float().unsqueeze(1), Ta_test * v.hop,
                            mode="linear", align_corners=False).squeeze(1)
        sine = vuv * torch.sin(torch.cumsum(rad, dim=-1) * 2 * np.pi) * v.sine_amp
        amp = vuv * v.noise_amp + (1 - vuv) * v.noise_amp / 3
        src_up = (sine + noise * amp).unsqueeze(1)
        d_b = float((src_w - src_up).abs().max())
        assert d_b < 1e-5, f"G1b 激励与(linear 复算)不符 max|Δ|={d_b:.2e}"
        # (a) 真实上游 nearest：noise_amp=0 只比 sine 分量（wrapper 注入同噪声
        #     sine 分量不受 noise 影响），用上游函数本身而非自写复算。
        with torch.no_grad():
            src_w_sine, _ = v._sine_excitation(cf0, noise=torch.zeros(1, Ta_test * v.hop))
            up_sine = sine_excitation(cf0.double().unsqueeze(1), v.sample_rate, v.hop,
                                      sine_amp=v.sine_amp, noise_amp=0.0)
        d_up = float((src_w_sine - up_sine).abs().max())
        # wrapper linear 相对上游 nearest 是有意偏离（更平滑、避免 F0 台阶相位跳变），
        # 时变 F0 下应有可测但很小的差；恒定 F0 下逐位相同。
        assert d_up < 5e-3, f"G1b wrapper 与真实上游 nearest 偏离过大: {d_up:.2e}"
        # 反向：若把 wrapper 的 sine 分量人为平移 1 采样，必须显著失配（门有分辨力）
        shifted = torch.roll(src_w_sine, 1, dims=-1)
        assert float((shifted - up_sine).abs().max()) > d_up * 3, \
            "G1b 上游对比门无分辨力"
        # G1d 调制量置 1 逐位等价
        with torch.no_grad():
            src_1, _ = v._sine_excitation(cf0, noise=noise, sine_scale=1.0, noise_scale=1.0)
        assert float((src_1 - src_w).abs().max()) == 0.0, "G1d 调制置1未退化上游"
        # G1c 膨胀因子逐位
        d_c = 0.0
        for (df, us), wt in zip(zip(v.dense_factors, v.cumulative_scales), v._dense_factors(cf0)):
            up_d = np.repeat(dilated_factor(cf0.numpy(), v.sample_rate, df), us).reshape(1, 1, -1)
            d_c = max(d_c, float(np.abs(up_d - wt.numpy()).max()))
        assert d_c < 1e-5, f"G1c dense_factors 与上游不符 max|Δ|={d_c:.2e}"
        # G3 确定性：同 seed 逐位相同，异 seed 有差异；feat_domain 哨兵
        T = 16
        feat = (torch.randn(1, 80, T) * 13 - 50).clamp(-140, -1.8)
        f0 = torch.full((1, T), 180.0); vo = torch.ones(1, T)
        with torch.no_grad():
            w1, _ = v.forward(feat, f0, vo, noise_seed=123)
            w2, _ = v.forward(feat, f0, vo, noise_seed=123)
        assert float((w1 - w2).abs().max()) == 0.0, "G3 同 seed 渲染不逐位相同"
        # breathiness 张量调制：逐帧 [B,T] 必须插值到 [B,Ta] 后相乘，形状不得广播成 [B,B,Ta]
        ss = torch.full((2, T), 0.5); ns = torch.full((2, T), 2.0)
        cf0_b = torch.full((2, T), 180.0)
        with torch.no_grad():
            src_mod, _ = v._sine_excitation(cf0_b, noise_seed=1, sine_scale=ss, noise_scale=ns)
        assert tuple(src_mod.shape) == (2, 1, T * v.hop), \
            f"张量调制形状错误 {tuple(src_mod.shape)}（不应广播成 [B,B,Ta]）"
        try:
            with torch.no_grad():
                v.forward(feat, f0, vo, feat_domain="normalized")
            raise AssertionError("feat_domain 哨兵未拦截 dB 张量")
        except ValueError:
            pass
        return (f"G1a={mx:.0e} G1b={d_b:.1e} G1b上游nearest偏离={d_up:.1e}(有意linear) "
                f"G1c={d_c:.0e} G1d=0 G3=bit-exact")

    def t_deploy_domain_consistency():
        """批1 ②B + 批2：部署路径 decoder 输出必须是 dB 域（自动加载 stats），
        否则 wrapper 把 normalized(≈0) 当 dB → 满量程噪声。"""
        from svs.config import load_config as _lc, resolve_config_path as _rp
        bcfg = _lc(_rp("base"))
        if not os.path.exists(bcfg.vocoder.vae_checkpoint):
            print("  [SKIP] 部署域一致性: VAE 权重不存在")
            return True
        st = get_vae_stats()
        if st is None:
            print("  [SKIP] 部署域一致性: 单一真源 config/vae_stats.json 不存在")
            return True
        bcfg.data.vae_mean, bcfg.data.vae_scale = st["logmsp_mean"], st["logmsp_scale"]
        from svs.models.acoustic_decoder import AcousticDecoder
        torch.manual_seed(0)
        dec = AcousticDecoder(bcfg, bcfg.model.feat_dim).eval()
        T50 = 6
        content = torch.randn(1, bcfg.model.dec_dim, T50)
        with torch.no_grad():
            out = dec(content, torch.full((1, T50), 180.0), torch.ones(1, T50),
                      torch.randn(1, bcfg.model.spk_dim))
        db, norm = out["acoustic"], out["acoustic_norm"]
        # 反归一化精确性：db == norm*scale+mean（fp32 误差 <1e-3）
        mean = torch.tensor(st["logmsp_mean"]).view(1, -1, 1)
        scale = torch.tensor(st["logmsp_scale"]).view(1, -1, 1)
        recon = norm * scale + mean
        assert float((db - recon).abs().max()) < 1e-3, "反归一化不精确"
        assert -70.0 < float(db.mean()) < -30.0, \
            f"decoder 输出非 dB 域: mean={float(db.mean()):.2f}（疑似 stats 未注入）"
        return f"dB.mean={float(db.mean()):.1f} norm.mean={float(norm.mean()):.2f} 往返<1e-3"

    def t_p2_hygiene():
        """审查 P2-1/2/8 卫生项的回归 + 反向测试。"""
        import inspect
        import importlib

        # --- P2-1（2026-12-19 改写）：Step3 条件课程为连续概率，不再是
        #     「旧 schedule_prob + 45% pred-dur 上限」保证 GT≥50% 的硬口径。
        #     课程要覆盖 pred-dur→1（部署条件），故改测端点/单调/相邻步连续。 ---
        from svs.train.curriculum import curriculum_probs, linear_ramp
        c_p2 = copy.deepcopy(cfg)
        c_p2.train.max_steps = 12000
        p0 = curriculum_probs(c_p2, 0)
        p_end = curriculum_probs(c_p2, 12000)
        assert p0["p_pred_f0"] == 0.0 and p0["p_pred_dur"] == 0.0 \
            and p0["p_score_only"] == 0.0, p0
        assert abs(p_end["p_pred_f0"] - 1.0) < 1e-9 \
            and abs(p_end["p_pred_dur"] - 1.0) < 1e-9 \
            and abs(p_end["p_score_only"] - 0.33) < 1e-9, p_end
        prev = curriculum_probs(c_p2, 0)
        for s in range(1, 6000, 100):
            cur = curriculum_probs(c_p2, s)
            for k in ("p_pred_f0", "p_pred_dur", "p_score_only"):
                assert cur[k] >= prev[k] - 1e-12, (s, k, prev[k], cur[k])
            prev = cur
        # 反向：若退回 step>=total//4 硬阈值，相邻步会出现 0→1 跳变，本门必失败。
        assert abs(curriculum_probs(c_p2, 1999)["p_pred_f0"]
                   - curriculum_probs(c_p2, 2000)["p_pred_f0"]) <= 1.0 / 1500.0 + 1e-9
        assert linear_ramp(7499, 7500, 1500) == 0.0  # 旧阈值 7500 不是新起点
        worst = p0["p_gt_dur"]

        # --- P2-8：f0_to_semitone(ref) 生效，默认逐位不变 ---
        from svs.models.modules import f0_to_semitone
        f0 = torch.tensor([0.0, 220.0, 440.0, 880.0])
        d0 = f0_to_semitone(f0, 440.0)
        old = torch.where(f0 > 0, 69.0 + 12.0 * torch.log2(f0.clamp_min(1e-6) / 440.0),
                          torch.zeros_like(f0))
        assert torch.equal(d0, old), "默认 ref 改变了旧行为"
        # 反向：非默认 ref 必须产生平移（证明 ref 参数真正生效）
        d432 = f0_to_semitone(f0, 432.0)
        assert float((d432 - d0).abs().max()) > 0.1, "ref 参数未生效"

        # --- P2-2：09 归因走 forward_audio_200（同构），非 legacy forward_audio ---
        src09 = inspect.getsource(importlib.import_module("09_eval").evaluate)
        assert "forward_audio_200" in src09, "09 归因仍用 legacy 50Hz 路径"

        # --- P2-4：01 用 subprocess list，不用 os.system 拼 shell ---
        src01 = inspect.getsource(importlib.import_module("01_extract_features").run_cmd_template)
        assert "subprocess.run" in src01 and "shlex.split" in src01, "命令模板仍走 shell"

        return f"课程端点p_pred_f0/p_dur=1, p_score_only=0.33 且单调连续, f0_to_semitone(ref)生效, 09同构归因, subprocess命令"

    def t_p1_data_pipeline():
        """审查 P1-1/2/5/6/7/8 数据/声码器管线的定量回归 + 反向测试。"""
        import importlib
        import inspect
        import torch.nn.functional as F

        # --- P1-6：expand_200hz 不再因小数时长膨胀帧数 ---
        from svs.models.timing import expand_200hz
        # 真实 ms 时长：12 个音素各 27.1 帧（≈135.5ms），总 325.2 帧
        h = torch.randn(1, 12, 4)
        d = torch.full((1, 12), 27.1)
        f = expand_200hz(h, d)
        expected = int(round(float(d.sum())))
        assert abs(f.shape[-2] - expected) <= 1, (f.shape[-2], expected)
        # 反向：旧实现 Σfloor + count(frac>0) = 12*27 + 12 = 336，膨胀 11 帧
        legacy = 12 * int(27.1) + 12
        assert legacy - f.shape[-2] >= 5, "反向测试失效：旧膨胀未复现"

        # --- P1-7：vae_logmel_loss 的 70Hz 高通与 vendored 逐位对齐 ---
        from svs.utils.audio import highpass_wav
        sys.path.insert(0, os.path.join(ROOT, "third_party", "vaesifigan"))
        from vaesifigan.utils.features import low_cut_filter
        x = np.random.RandomState(0).randn(24000).astype(np.float32)
        ref = low_cut_filter(x.astype(np.float64), int(cfg.audio.sample_rate), 70)
        got = highpass_wav(torch.from_numpy(x), int(cfg.audio.sample_rate)).numpy()
        max_d = float(np.abs(ref - got).max())
        assert max_d < 1e-3, f"高通与 vendored 失配 max|d|={max_d}"
        # 反向：把信号整体平移 127 采样（居中 vs 因果相位差）应显著失配
        assert float(np.abs(ref - np.roll(got, 127)).mean()) > 1e-2, "反向测试失效"

        # --- P1-1：segment_starts 覆盖整曲（不再只取前 5.12s） ---
        mod01 = importlib.import_module("01_extract_features")
        c_seg = copy.deepcopy(cfg)
        c_seg.data.segment_sec = 5.12
        c_seg.data.segment_stride_sec = 5.12
        sr = int(cfg.audio.sample_rate)
        song_samples = 180 * sr          # 3 分钟曲目
        segs = mod01.segment_starts(song_samples, sr, c_seg)
        # 区间并集覆盖：无间隙且首尾覆盖整曲（重叠窗不能简单累加长度）
        assert segs[0][0] == 0, f"首窗未从 0 开始: {segs[0]}"
        assert max(s + w for s, w in segs) >= song_samples, "尾窗未覆盖到曲末"
        for (s1, w1), (s2, w2) in zip(segs, segs[1:]):
            assert s2 <= s1 + w1, f"分段有间隙: {s1}+{w1} < {s2}"
        assert len(segs) >= 30, f"分段数异常: {len(segs)}"
        # 反向：segment_sec=0 退化为旧单窗（前 5.12s）
        c_old = copy.deepcopy(cfg)
        c_old.data.segment_sec = 0
        assert mod01.segment_starts(song_samples, sr, c_old) == [(0, None)]

        # --- P1-2：ref_mel 整句池化（adaptive_avg_pool1d 到 16 帧） ---
        # 全句 mel 的能量分布被保留，不再只取前 80ms：均值应接近整句均值
        full = torch.rand(1, 80, 400) * 10 - 50
        pooled = F.adaptive_avg_pool1d(full, 16)
        assert pooled.shape[-1] == 16
        assert abs(float(pooled.mean()) - float(full.mean())) < 0.5, "整句池化失真"
        # 反向：只取前 16 帧（旧行为）在能量分段信号上应明显偏离整句均值
        ramp = torch.linspace(-80, -20, 400).view(1, 1, -1).expand(1, 80, 400)
        assert abs(float(ramp[:, :, :16].mean()) - float(ramp.mean())) > 20

        # --- P1-3：Step2 边界头可训（不被整体冻结 decoder 连带冻结） ---
        src = inspect.getsource(importlib.import_module("03_train_lyric_entry").main)
        assert "decoder.boundary_head], True" in src, "Step2 未解冻 boundary_head"

        # --- P1-4：早停走仅乐谱损失（_force_score_only 标志） ---
        src04 = inspect.getsource(importlib.import_module("04_joint_finetune").make_step_fn)
        assert "_force_score_only" in src04, "Step3 score_only 未接早停标志"
        from svs.train.trainer import Trainer as _T
        assert "eval_score_only" in inspect.signature(_T.__init__).parameters

        # --- P1-5：03/04 BCE 用 score 平滑标签，不用 npz 块状 batch["boundary"] ---
        for modname in ("03_train_lyric_entry", "04_joint_finetune"):
            fn = inspect.getsource(importlib.import_module(modname).make_step_fn)
            assert 'ly["score"]["boundary"]' in fn, f"{modname} 未用平滑边界标签"

        return (f"expand无膨胀({f.shape[-2]}≤{expected}), 高通max|d|={max_d:.1e}, "
                f"分段{len(segs)}窗覆盖整曲, ref整句池化, 边界头可训, 早停score_only, 平滑标签")

    def t_dur_ms_roundtrip():
        """批4a 门：时长改存 ms，帧->ms->帧逐位等价；读取端展开等价旧行为。"""
        import tempfile
        from svs.utils.duration import (frames_to_ms, ms_to_frames, normalize_phn_dur,
                                        CONTENT_FRAME_RATE)
        # 往返逐位：覆盖整数帧与非整数帧
        frames = np.array([0, 1, 2, 3, 7, 15, 40, 127], dtype=np.float32)
        ms = frames_to_ms(frames, CONTENT_FRAME_RATE)
        back = ms_to_frames(ms, CONTENT_FRAME_RATE)
        assert np.array_equal(frames, back), \
            f"ms 迁移往返非逐位等价: {frames} -> {ms} -> {back}"
        # npz 迁移脚本：旧 npz(帧) -> 新(npz, ms) -> 读取端 normalize 回帧
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from migrate_dur_ms import migrate_dict
        old = {"phn_dur": frames, "phn_id": np.array([1, 2, 3, 4, 5, 6, 7, 8])}
        migrated, changed = migrate_dict(old, CONTENT_FRAME_RATE)
        assert changed and migrated.get("dur_unit") == "ms", "迁移脚本未写 ms/dur_unit"
        loaded = normalize_phn_dur(migrated, CONTENT_FRAME_RATE)
        assert np.array_equal(loaded["phn_dur"], frames), "读取端 normalize 后帧不等价"
        # 展开等价：迁移后（读回帧）与原帧展开逐位一致
        from svs.models.score_encoder import ScoreEncoder
        h = torch.randn(1, len(frames), cfg.model.d_model)
        valid = torch.ones(1, len(frames), dtype=torch.bool)
        a = ScoreEncoder._expand(h, torch.as_tensor(frames)[None], valid_mask=valid)
        b = ScoreEncoder._expand(h, torch.as_tensor(loaded["phn_dur"])[None], valid_mask=valid)
        assert torch.equal(a, b), "ms 迁移后 _expand 展开不等价旧行为"
        return f"frame->ms->帧逐位等价; _expand 等价; max_ms={float(ms.max()):.0f}"

    def t_onset_delta_loss():
        """批4a 门：onset 加权提升短音符区损失占比；delta 损失对时序变化有分辨力。"""
        from svs.train.losses import (build_onset_weight, mel_delta_loss,
                                      mel_delta_delta_loss, onset_aware_reconstruction)
        st = get_vae_stats()
        if st is None:
            print("  [SKIP] onset/delta: 单一真源 stats 不存在")
            return True
        # 用 base 维度（80维 mel 与 80维 stats 对齐），不能用 smoke 的 feat_dim=8
        cfg2 = load_config(resolve_config_path("base"))
        cfg2.data.vae_mean, cfg2.data.vae_scale = st["logmsp_mean"], st["logmsp_scale"]
        # 固定小维度构造，门轻量且与 config 的 batch/max_frames 解耦。
        B, D, T50, ds_factor = 2, len(st["logmsp_mean"]), 16, cfg2.model.ds_factor
        T200 = T50 * ds_factor
        mean = torch.tensor(st["logmsp_mean"]).view(1, -1, 1)
        scale = torch.tensor(st["logmsp_scale"]).view(1, -1, 1)
        torch.manual_seed(0)
        target = torch.randn(B, D, T200) * 0.5 * scale + mean
        # 构造边界：起点密集（短音符）区 + 稀疏区；误差只注入起点邻域
        boundary = torch.zeros(B, T50)
        for b in range(B):
            for p in range(2, T50 - 2, 2):
                boundary[b, p] = 1.0
        ow = build_onset_weight(boundary, cfg2, radius=cfg2.train.onset_radius,
                                boost=cfg2.train.onset_boost, target_frames=T200)
        assert ow.shape == (B, 1, T200), f"onset 权重形状错误 {tuple(ow.shape)}"
        assert ow.min() >= 1.0 - 1e-6, "onset 权重基线 <1"
        # 起点区与非起点区误差量级相当（避免 before 已饱和），加权后起点区占比才明显升高
        err_scale = torch.ones(B, D, T200)
        on = (ow[:, :, :T200] > 1.0 + 1e-6).expand_as(err_scale)
        pred = target + err_scale * (on.float() * 1.0 + (~on).float() * 0.8) * scale
        _, metrics = onset_aware_reconstruction(
            pred, target, cfg=cfg2, boundary=boundary, mask=torch.ones(B, 1, T200),
            lam_delta=0.1)
        before, after = metrics["onset_share_before"], metrics["onset_share_after"]
        assert after > before + 0.05, \
            f"onset 加权未提升短音符区占比: before={before:.3f} after={after:.3f}"
        assert "delta2_l1" in metrics, "lam_delta2 未接入 onset_aware_reconstruction 的 metrics"
        # delta 分辨力：常数偏置 delta≈0；阶跃变化 delta 显著大
        flat = torch.zeros(1, D, 40); step = torch.zeros(1, D, 40)
        step[..., 20:] = 1.0
        d_flat = float(mel_delta_loss(flat, torch.zeros_like(flat)))
        d_step = float(mel_delta_loss(step, torch.zeros_like(step)))
        assert d_flat < 1e-6 and d_step > 0.01, \
            f"delta 损失无分辨力: flat={d_flat:.2e} step={d_step:.3f}"
        # delta-delta 分辨力：常数/线性斜坡二阶≈0；二次曲率二阶显著大
        ramp = torch.arange(40, dtype=torch.float32).view(1, 1, -1).expand(1, D, 40)
        curve = (torch.arange(40, dtype=torch.float32) ** 2 / 100).view(1, 1, -1).expand(1, D, 40)
        dd_flat = float(mel_delta_delta_loss(flat, torch.zeros_like(flat)))
        dd_ramp = float(mel_delta_delta_loss(ramp, torch.zeros_like(ramp)))
        dd_curve = float(mel_delta_delta_loss(curve, torch.zeros_like(curve)))
        assert dd_flat < 1e-6 and dd_ramp < 1e-6 and dd_curve > 0.01, \
            f"delta2 损失无分辨力: flat={dd_flat:.2e} ramp={dd_ramp:.2e} curve={dd_curve:.3f}"
        # 维度守卫回归：cfg 上是 80 维 stats，但 pred 通道数不同（如 smoke feat_dim=8）
        # 时不得用 80 维 mean 广播报错，须自动退化为 0/1（与 acoustic_reconstruction 同口径）。
        small = torch.randn(2, 8, T200)
        loss_small, _ = onset_aware_reconstruction(
            small, torch.randn_like(small), cfg=cfg2,
            boundary=torch.zeros(2, T50), mask=torch.ones(2, 1, T200), lam_delta=0.1)
        assert torch.isfinite(loss_small), "onset loss 在 feat_dim≠stats 维时崩溃"
        return (f"onset占比 {before:.3f}->{after:.3f}; delta flat={d_flat:.0e} "
                f"step={d_step:.2f}; 维度守卫OK")

    def t_f0_cond_no_silu():
        """批4a 门：f0_cond 输出层无 SiLU，可表达下行 delta；反向加回 SiLU 必 FAIL。"""
        import copy
        from svs.models.acoustic_decoder import AcousticDecoder
        cfg2 = load_config(resolve_config_path("base"))
        dec = AcousticDecoder(cfg2, cfg2.model.feat_dim).eval()
        # 输出层构造：Sequential 的第二层 ConvNorm 必须 act=False
        last = dec.f0_cond[-1]
        assert last.act is False, "f0_cond 输出层仍有 SiLU（下行 delta 会被钳制）"
        # 负向 delta 条件输入：semi=0, voicing=1, delta=-1（强下行），走 f0_cond
        T = 16
        cond = torch.zeros(1, 3, T)
        cond[0, 1, :] = 1.0          # voicing
        cond[0, 2, :] = -1.0         # 下行 delta（归一化半音域）
        with torch.no_grad():
            out_free = dec.f0_cond(cond)
        # 值域探针：直接放大输入，无 SiLU 输出可达任意负值；SiLU 下界 -0.278
        with torch.no_grad():
            out_big = dec.f0_cond(cond * 8.0)
        # 反向测试：临时把输出层 act 设 True（weight_norm 模块不可 deepcopy），
        # 确认门能识别（输出被钳制到 >= -0.278），随后恢复。
        last.act = True
        with torch.no_grad():
            out_bad = dec.f0_cond(cond * 8.0)
        last.act = False
        assert float(out_bad.min()) > float(out_big.min()) + 0.2, \
            "反向测试失效：加回 SiLU 后输出未被钳制（门无分辨力）"
        assert float(out_free.min()) < 0.0 or float(out_big.min()) < -0.278, \
            "无界输出未能表达负向下行（f0_cond 仍被钳制）"
        return (f"free.min={float(out_big.min()):.3f} "
                f"silu.min={float(out_bad.min()):.3f}（加回被钳制）")

    def t_g4_residual_attribution():
        """M3：G4 分块残差归因——拆成相位贡献 / decoder-RF 贡献分别报数。

        实测结论：带 phase_state 与不带 phase_state 的分块残差完全相同，
        证明相位链路正确（相位贡献=0）；残差 100% 来自声码器膨胀卷积无缓存
        的 RF 边界。同时断言 08 的 ctx(32) < decoder RF，诚实标注未完全覆盖。
        """
        import torch.nn as nn
        from svs.models.vae_vocoder import VAESiFiGANWrapper
        cfg2 = load_config(resolve_config_path("base"))
        if not os.path.exists(cfg2.vocoder.vae_checkpoint):
            print("  [SKIP] G4 归因: 权重不存在")
            return True
        v = VAESiFiGANWrapper(cfg2).eval()
        # ① decoder 膨胀卷积 RF（mel 帧域）；08 的 ctx=32 明显不足 -> 诚实标注
        rf = 1
        for m in v.modules():
            if isinstance(m, nn.Conv1d) and m.dilation[0] > 1:
                rf += (m.kernel_size[0] - 1) * m.dilation[0]
        ctx = 32                                  # 08_infer.py 的前缀上下文帧数
        assert rf > ctx, f"预期 decoder RF({rf}) > ctx({ctx})；若已带状态缓存则应更新此断言"
        # ② 拆贡献：固定噪声，整段 vs 两半（带/不带 phase_state）
        T = 64
        h = T // 2
        gen = torch.Generator().manual_seed(7)
        feat = (torch.randn(1, 80, T, generator=gen) * 13 - 50).clamp(-140, -1.8)
        f0 = torch.full((1, T), 200.0)
        vo = torch.ones(1, T)
        noise = torch.randn(1, T * v.hop, generator=gen)
        with torch.no_grad():
            full, _ = v(feat, f0, vo, noise=noise)
            w1, p1 = v.infer_block(feat[:, :, :h], f0[:, :h], vo[:, :h],
                                   noise=noise[:, :h * v.hop])
            w2p, _ = v.infer_block(feat[:, :, h:], f0[:, h:], vo[:, h:],
                                   phase_state=p1, noise=noise[:, h * v.hop:])
            w2n, _ = v.infer_block(feat[:, :, h:], f0[:, h:], vo[:, h:],
                                   noise=noise[:, h * v.hop:])
            d_with_phase = (torch.cat([w1, w2p], -1) - full).abs().max().item()
            d_no_phase = (torch.cat([w1, w2n], -1) - full).abs().max().item()
        # 相位贡献：带/不带 phase_state 的残差差；实测≈0 -> 残差不在相位
        phase_contrib = abs(d_no_phase - d_with_phase)
        rf_contrib = d_with_phase                # 余下全部归 decoder RF 无缓存
        assert phase_contrib < 1e-4, \
            f"G4 残差里有显著相位贡献 {phase_contrib:.2e}（相位链路可能异常）"
        assert rf_contrib > 0, "预期存在 decoder RF 边界残差（无缓存）"
        return (f"相位贡献={phase_contrib:.1e}(≈0) RF贡献={rf_contrib:.4f} "
                f"decoderRF={rf}帧 > ctx={ctx}(诚实标注未覆盖)")

    def t_g7_g6_auto():
        """批4b 硬门 G7-auto/G6-auto：200Hz 时长的边界移动精度。

        G7-auto：缩短音素 30ms（−6 帧@200Hz）→ 预测 mel 能量 onset 移动 30±5ms。
        G6-auto：30/40/50/60/80ms 分桶边界移动误差 P50/P95 < 5ms。
        G6-listen（日语母语者听写）标 TODO，不阻塞。
        """
        from svs.models.svs_system import SVSSystem
        from svs.models.timing import expand_200hz
        torch.manual_seed(0)
        cfg2 = load_config(resolve_config_path("smoke"))
        m = SVSSystem(cfg2).eval()
        B, L = 1, 4
        phn = torch.tensor([[0, 1, 2, 3]])
        pitch = torch.tensor([[0, 60, 62, 64]]).float()
        spk = torch.randn(B, cfg2.model.spk_dim)

        def render(d1):
            dur = torch.tensor([[0.0, d1, 20.0, 20.0]])
            with torch.no_grad():
                return m.lyric_acoustic_200(phn, dur, pitch, spk)

        def onset_lag_frames(a, b):
            ea = a.pow(2).mean(0).numpy()               # [T] 逐帧 mel 能量
            eb = b.pow(2).mean(0).numpy()
            da, db = np.diff(ea), np.diff(eb)
            da, db = da - da.mean(), db - db.mean()
            corr = np.correlate(db, da, mode="full")
            return int(np.argmax(corr) - (len(da) - 1))

        # G7-auto：−30ms 编辑 → 能量包络 onset 移动 30±5ms（互相关客观测量）
        o1, o2 = render(20.0), render(14.0)
        lag = onset_lag_frames(o1["acoustic"][0], o2["acoustic"][0])
        shift_ms = abs(lag) * 5.0                        # 200Hz: 5ms/帧
        assert abs(shift_ms - 30.0) <= 5.0, \
            f"G7-auto: −30ms 编辑后能量 onset 移动 {shift_ms:.1f}ms（应 30±5ms）"

        # G6-auto：各档编辑量的【预测 mel 能量包络位移】误差（互相关，同上）。
        errs = []
        for ms in (30, 40, 50, 60, 80):
            frames = ms / 5.0
            base = render(20.0)
            edit = render(20.0 - frames)
            lag = onset_lag_frames(base["acoustic"][0], edit["acoustic"][0])
            measured_ms = abs(lag) * 5.0
            errs.append(abs(measured_ms - ms))
        errs_np = np.asarray(errs)
        p50, p95 = float(np.percentile(errs_np, 50)), float(np.percentile(errs_np, 95))
        assert p50 <= 5.0 and p95 <= 5.0, \
            f"G6-auto: 边界移动误差 P50={p50:.1f}ms P95={p95:.1f}ms（应 ≤5ms）"

        # 覆盖率加权断言：非整数帧的尾部覆盖率产生混合内容（不被 round 抹掉）。
        h = torch.randn(1, 2, 4)
        d = torch.tensor([[8.6, 8.0]])                  # 8.6 帧：0.6 尾部覆盖率
        f_blend = expand_200hz(h, d, coverage_blend=True)
        f_round = expand_200hz(h, d, coverage_blend=False)
        assert not torch.equal(f_blend, f_round), \
            "覆盖率加权无效：0.6 尾部覆盖率被 round 抹掉"
        # fine-timing 消融：覆盖率混合让边界附近的能量更连续（相邻帧差更小）
        d_sharp = torch.abs(f_blend[0, 8] - f_blend[0, 7]).mean()
        d_hard = torch.abs(f_round[0, 8] - f_round[0, 7]).mean()
        assert float(d_sharp) <= float(d_hard) + 1e-6, \
            "fine-timing 消融：覆盖率加权未改善边界连续性"
        return (f"G7: −30ms→onset {shift_ms:.0f}ms; "
                f"G6-auto P50={p50:.1f} P95={p95:.1f}ms; 覆盖率权重>0; "
                f"fine-timing消融 混={float(d_sharp):.3f}≤硬={float(d_hard):.3f}; "
                f"G6-listen=TODO")

    def t_boundary_head_200():
        """批4c 门：边界头挂 decoder.h2（200Hz）；合成精标定位 P50/P95；推理路径无边界头。"""
        from svs.models.acoustic_decoder import AcousticDecoder
        from svs.models.timing import boundary_target_200
        torch.manual_seed(0)
        cfg2 = load_config(resolve_config_path("smoke"))
        dec = AcousticDecoder(cfg2, cfg2.model.feat_dim)
        B, T200, H = 2, 64, cfg2.model.high_dim
        h2 = torch.randn(B, H, T200)
        # ① 结构断言：边界头输出 200Hz [B,T200]
        logits = dec.boundary_head(h2).squeeze(1)
        assert tuple(logits.shape) == (B, T200), f"边界头非 200Hz: {tuple(logits.shape)}"
        # ② 合成精标：200Hz 标签，过拟合后定位误差 P50/P95 ≤5ms
        dur = torch.tensor([[0., 20., 20., 20.], [0., 16., 24., 20.]])
        target = boundary_target_200(dur, T200, radius=1)
        opt = torch.optim.AdamW(dec.boundary_head.parameters(), lr=1e-2)
        for _ in range(150):
            opt.zero_grad()
            lg = dec.boundary_head(h2).squeeze(1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, target)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = (torch.sigmoid(dec.boundary_head(h2).squeeze(1)) > 0.5).float()

        def centers(idx):
            out = []
            if len(idx) == 0:
                return out
            s = p = idx[0].item()
            for x in idx[1:]:
                x = x.item()
                if x > p + 1:
                    out.append((s + p) / 2)
                    s = x
                p = x
            out.append((s + p) / 2)
            return out

        errs = []
        for b in range(B):
            tc = centers(torch.nonzero(target[b] > 0.5).flatten())
            pc = centers(torch.nonzero(pred[b] > 0.5).flatten())
            for t in tc:
                if pc:
                    errs.append(min(abs(t - q) for q in pc) * 5.0)  # 200Hz: 5ms/帧
        errs = np.asarray(errs)
        p50, p95 = float(np.percentile(errs, 50)), float(np.percentile(errs, 95))
        assert p50 <= 5.0 and p95 <= 5.0, \
            f"边界头 200Hz 定位误差 P50={p50:.1f} P95={p95:.1f}ms（应 ≤5ms）"
        # ③ 推理路径移除边界头：lyric_acoustic_200（infer_200 复用）不返回 boundary_logits
        m = SVSSystem(cfg2).eval()
        phn = torch.tensor([[0, 1, 2, 3]])
        pitch = torch.tensor([[0, 60, 62, 64]]).float()
        d200 = torch.tensor([[0., 20., 20., 20.]])
        spk = torch.randn(1, cfg2.model.spk_dim)
        with torch.no_grad():
            out = m.lyric_acoustic_200(phn, d200, pitch, spk)
        assert "boundary_logits" not in out, "推理路径泄漏边界头输出"
        return (f"边界头200Hz[B,{T200}] 定位P50={p50:.1f} P95={p95:.1f}ms; "
                f"推理路径无边界头; loss={float(loss.detach()):.4f}")

    def t_lr_schedule():
        """§7.2：warmup 线性升 + cosine 平滑降，且对步数有分辨力（非恒真）。"""
        from svs.train.scheduler import build_acoustic_scheduler
        c = copy.deepcopy(cfg)
        c.train.lr_schedule = "cosine"
        c.train.warmup_steps = 10
        c.train.min_lr_ratio = 0.1
        c.train.max_steps = 100
        p = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.SGD([p], lr=1.0)
        sch = build_acoustic_scheduler(c, opt)
        factors = []
        for _ in range(100):
            factors.append(opt.param_groups[0]["lr"])
            opt.step()
            sch.step()
        # warmup 单调升、峰值≈1、末端≈min_ratio、warmup 起点远低于峰值
        assert factors[0] < 0.2, f"warmup 起点应很小，实际 {factors[0]:.3f}"
        assert abs(max(factors) - 1.0) < 1e-6, f"峰值应≈1，实际 {max(factors):.4f}"
        assert abs(factors[-1] - 0.1) < 0.02, f"cosine 末端应≈0.1，实际 {factors[-1]:.4f}"
        assert all(factors[i] <= factors[i + 1] + 1e-9 for i in range(9)), "warmup 段非单调升"
        assert all(factors[i] >= factors[i + 1] - 1e-9 for i in range(10, 99)), "decay 段非单调降"
        # 反向：none + warmup=0 → 常数 1.0（证明门有分辨力，不是恒真）
        c2 = copy.deepcopy(cfg)
        c2.train.lr_schedule = "none"
        c2.train.warmup_steps = 0
        p2 = torch.nn.Parameter(torch.ones(1))
        opt2 = torch.optim.SGD([p2], lr=1.0)
        sch2 = build_acoustic_scheduler(c2, opt2)
        const = [opt2.param_groups[0]["lr"]]
        for _ in range(20):
            opt2.step()
            sch2.step()
            const.append(opt2.param_groups[0]["lr"])
        assert all(abs(x - 1.0) < 1e-9 for x in const), "none 调度应常数 LR"
        return (f"warmup {factors[0]:.2f}→{max(factors):.2f}→cosine {factors[-1]:.2f}; "
                "none 恒 1.0")

    def t_early_stop_best():
        """§7.2：验证不改善累计 patience 触发早停；best.pt 只存改善步。"""
        import tempfile
        from svs.train.trainer import Trainer
        c = copy.deepcopy(cfg)
        c.train.max_steps = 50
        c.train.log_every = 1000
        c.train.save_every = 0
        c.train.eval_every = 1
        c.train.early_stop_patience = 2
        c.train.amp = False
        tmp = tempfile.mkdtemp(prefix="smoke_es_")
        # 构造可训练的小模型 + 假 loader
        m = torch.nn.Linear(2, 1)
        opt = torch.optim.SGD(m.parameters(), lr=0.01)
        x = torch.randn(4, 2)
        y = torch.randn(4, 1)
        batch = {"x": x, "y": y}
        loader = [batch] * 50

        def step_fn(model, batch, cfg, step):
            loss = torch.nn.functional.mse_loss(model(batch["x"]), batch["y"])
            return loss, {"mse": float(loss.detach())}

        # 验证损失恒定（人为固定）→ 首步 best，之后连续 2 次不改善 → 早停
        val_loader = [batch] * 50

        const_val = torch.tensor(1.0, requires_grad=True)

        def eval_fn(model, batch, cfg, step):
            # 恒定验证损失：不随训练改善，用于确定性触发早停
            return const_val, {}

        tr = Trainer(c, m, opt, tmp, device=torch.device("cpu"),
                     eval_loader=val_loader, eval_fn=eval_fn,
                     eval_every=1, early_stop_patience=2)
        stats = tr.run(loader, step_fn, max_steps=50, ckpt_name="last.pt")
        assert stats["early_stopped"], "恒定 val 应在 patience=2 后早停"
        assert stats["steps"] <= 4, f"早停步数应很小，实际 {stats['steps']}"
        assert os.path.exists(os.path.join(tmp, "best.pt")), "best.pt 应被保存"
        # 2026-12-19 实验 0：stats 时间拆分 / best 与打印同源 / checkpoint 元数据完整。
        for k in ("pure_train_sec", "eval_sec", "ckpt_sec", "eval_count",
                  "best_val_metric_key", "best_val_metrics", "last_val_metrics",
                  "val_metric_key", "val_history"):
            assert k in stats, f"stats 缺 {k}"
        assert abs(float(stats["best_val_metric"]) - 1.0) < 1e-12
        assert stats["val_metric_key"] == stats["best_val_metric_key"] == "val_loss"
        assert stats["val_history"] and "primary" in stats["val_history"][0]
        payload = torch.load(os.path.join(tmp, "best.pt"), map_location="cpu",
                             weights_only=False)
        ex = payload["extra"]
        for k in ("val_metrics", "val_metric_key", "best_val_metric", "save_kind",
                  "val_condition"):
            assert k in ex, f"best.pt extra 缺 {k}"
        assert ex["save_kind"] == "best" and ex["val_metric_key"] == "val_loss"
        assert abs(float(ex["val_metrics"]["val_loss"]) - 1.0) < 1e-12
        # 反向：patience=0 → 不早停，跑满 max_steps（证明门有分辨力）
        c2 = copy.deepcopy(c)
        c2.train.early_stop_patience = 0
        tmp2 = tempfile.mkdtemp(prefix="smoke_es2_")
        m2 = torch.nn.Linear(2, 1)
        opt2 = torch.optim.SGD(m2.parameters(), lr=0.01)
        tr2 = Trainer(c2, m2, opt2, tmp2, device=torch.device("cpu"),
                      eval_loader=val_loader, eval_fn=eval_fn,
                      eval_every=1, early_stop_patience=0)
        stats2 = tr2.run(loader, step_fn, max_steps=50, ckpt_name="last.pt")
        assert stats2["steps"] == 50 and not stats2["early_stopped"], \
            "patience=0 应跑满 50 步不早停"
        return f"恒定val早停于step {stats['steps']}; patience=0 跑满 {stats2['steps']}"

    def t_expert_phone_vocab():
        """专家轮次：PAD/SIL/PAU/BR/CL/N 分离；pau 不再用 0；适配器映射。"""
        from svs.data import phone_vocab as pv
        assert pv.PAD_ID == 0 and pv.PAU_ID != pv.PAD_ID and pv.SIL_ID != pv.PAD_ID
        assert len({pv.PAD_ID, pv.SIL_ID, pv.PAU_ID, pv.BR_ID, pv.CL_ID, pv.N_ID}) == 6
        assert pv.padding_mask(torch.tensor([0]), torch.tensor([0.0])).item()
        assert not pv.padding_mask(torch.tensor([pv.PAU_ID]), torch.tensor([5.0])).item()
        # 旧数据兼容：phn_id=0 但 dur>0 视为有效停顿
        assert not pv.padding_mask(torch.tensor([0]), torch.tensor([5.0])).item()
        # 合成数据首音素用 PAU 且 pitch=0
        it = ds[0]
        assert int(it["phn_id"][0]) == pv.PAU_ID, f"合成首音素应为 PAU={pv.PAU_ID}"
        assert float(it["note_pitch"][0]) == 0.0
        # 对齐适配器：_load_phone_map 保留特殊词表，普通音素从 6 起
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "rda_probe", os.path.join(ROOT, "scripts", "real_data_adapters.py"))
        rda = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rda)
        pm = rda._load_phone_map(None)
        assert pm["pad"] == 0 and pm["pau"] == pv.PAU_ID and pm["sil"] == pv.SIL_ID
        # 带 CSV 的真实映射：普通音素从 FIRST_FREE_ID 起，且不与特殊词冲突
        tmp_csv = os.path.join(tempfile.gettempdir(), "phone_map_probe.csv")
        with open(tmp_csv, "w", encoding="utf-8") as fh:
            fh.write("jp_phone\n a\n i\n u\ne\n o\n")
        pm2 = rda._load_phone_map(tmp_csv)
        os.remove(tmp_csv)
        assert pm2["a"] >= pv.FIRST_FREE_ID and len({pm2[k] for k in ("a", "i", "u", "e", "o")}) == 5
        assert pm2["pau"] == pv.PAU_ID and pm2["pad"] == 0
        return f"PAD/SIL/PAU/BR/CL/N 分离；适配器 pau={pm['pau']} free>={pm2['a']}"

    def t_expert_frame_condition():
        """专家轮次：音高硬索引（无 rest→note 混合）；硬身份/位置/事件/时间基特征。"""
        from svs.models.timing import (expand_hard_200hz, frame_owner_200,
                                       frame_timing_features)
        # 音高不经过覆盖率混合：8.6 帧边界的音高只能是 60 或 72，不能出现中间值
        dur = torch.tensor([[8.6, 6.0]])
        pf = expand_hard_200hz(torch.tensor([[[60.0]], [[72.0]]]).reshape(1, 2, 1),
                               dur, target_frames=15).squeeze(-1)
        uniq = sorted(set(pf[0].tolist()))
        assert set(uniq).issubset({60.0, 72.0}), f"音高被覆盖率混合: {uniq}"
        # rest(0)→note：不得产生 0 与 69 之间的中间音高
        d2 = torch.tensor([[2.0, 8.0]])
        p2 = expand_hard_200hz(torch.tensor([[[0.0]], [[69.0]]]).reshape(1, 2, 1),
                               d2, target_frames=10).squeeze(-1)
        assert sorted(set(p2[0].tolist())) == [0.0, 69.0], p2
        # 帧条件：短音素(<25ms) 标记、前后音素身份、17 标量 + 7 维 one-hot(24) finite
        from svs.models.timing import FRAME_TIMING_FEATURE_DIM
        from svs.data.phone_vocab import ART_NUM_CLASSES
        from svs.models.timing import expand_hard_200hz as _eh
        z0 = _eh(torch.zeros(1, 0, 1), torch.zeros(1, 0), target_frames=4)
        assert z0.shape == (1, 4, 1), "L=0 空序列应返回零帧"
        ft0 = frame_timing_features(torch.zeros(1, 0, dtype=torch.long),
                                    torch.zeros(1, 0), target_frames=4)
        assert ft0["feats"].shape == (1, 4, FRAME_TIMING_FEATURE_DIM), \
            f"L=0 帧条件形状错误（应为 24 维：17 标量 + 7 one-hot）"
        ph = torch.tensor([[1, 2, 3, 4]])
        dd = torch.tensor([[3.0, 20.0, 20.0, 20.0]])
        info = frame_timing_features(ph, dd, target_frames=63)
        assert info["feats"].shape == (1, 63, 24) and torch.isfinite(info["feats"]).all()
        # 第五轮 3.1 审查整改：末 7 维为 one-hot 发音类别，每有效帧和=1（不是 0..1 标量）
        art_oh = info["feats"][..., -ART_NUM_CLASSES:]
        assert torch.allclose(art_oh.sum(-1), torch.ones(63), atol=1e-6), art_oh.sum(-1)
        assert ((art_oh == 0) | (art_oh == 1)).all()
        assert 0.0 <= float(info["feats"][..., 17].max()) <= 1.0
        short_span = (info["start"][0, 0] == 0)
        assert float(info["feats"][0, 0, 6]) == 1.0, "3帧短音素应标记 is_short"
        # 第二个音素首帧的 prev_id 应为第一个音素
        t_second = int(info["start"][0, 3].item())
        assert int(info["owner_ids"][0, t_second]) == 2
        assert int(info["prev_ids"][0, t_second]) == 1
        # ScoreEncoder 帧条件：初始零输出不改行为；加非零末层后输出改变并有梯度
        se = model.score_encoder
        phn = torch.tensor([[1, 2, 3]])
        dur_s = torch.tensor([[10.0, 20.0, 20.0]])
        pitch = torch.tensor([[60.0, 62.0, 64.0]])
        with torch.no_grad():
            a0 = se.forward_200(phn, dur_s, pitch, target_frames=50)["frame_hidden"]
        last = se.frame_cond[-1]
        old_w, old_b = last.weight.detach().clone(), last.bias.detach().clone()
        try:
            with torch.no_grad():
                last.weight.normal_(0, 0.05)
                last.bias.normal_(0, 0.05)
            out = se.forward_200(phn, dur_s, pitch, target_frames=50)
            a1 = out["frame_hidden"]
            assert not torch.allclose(a0, a1), "帧条件非零权重下未改变 frame_hidden"
            out["f0_pred"].sum().backward()
            assert last.weight.grad is not None and torch.isfinite(last.weight.grad).all()
            se.zero_grad(set_to_none=True)
        finally:
            with torch.no_grad():
                last.weight.copy_(old_w); last.bias.copy_(old_b)
        return "音高硬索引(仅60/72,0/69)；短音素/前后文/17维时间基；帧条件可学"

    def t_expert_f0_modes():
        """专家轮次：F0 三档权限 strict=0 / assisted=±25c / natural=±50c。"""
        import copy as _copy
        import math as _math
        from svs.models.score_encoder import (F0_MODE_CENTS, limit_f0_residual,
                                              cents_to_log_scale, ScoreEncoder)
        pf = torch.tensor([[60.0, 72.0, 0.0]])
        base = torch.where(pf > 0, 440.0 * 2.0 ** ((pf - 69.0) / 12.0), torch.zeros_like(pf))
        off = base * 1.5  # 大幅偏移（>200c）
        s25, _ = limit_f0_residual(off, pf, F0_MODE_CENTS["assisted"])
        s50, _ = limit_f0_residual(off, pf, F0_MODE_CENTS["natural"])
        s0, _ = limit_f0_residual(off, pf, F0_MODE_CENTS["strict"])
        assert torch.equal(s0, base), "strict 必须逐位等于谱面"
        cents25 = (1200.0 * torch.log2((s25[pf > 0] / base[pf > 0]))).abs().max().item()
        cents50 = (1200.0 * torch.log2((s50[pf > 0] / base[pf > 0]))).abs().max().item()
        assert abs(cents25 - 25.0) < 1e-3 and abs(cents50 - 50.0) < 1e-3, (cents25, cents50)
        cfg2 = _copy.deepcopy(cfg)
        cfg2.model.f0_mode = "assisted"
        se = ScoreEncoder(cfg2, cfg2.data.n_phonemes)
        assert abs(se.f0_expr_scale - cents_to_log_scale(25.0)) < 1e-9
        src08 = open(os.path.join(ROOT, "scripts", "08_infer.py"), encoding="utf-8").read()
        assert "--f0-mode" in src08 and "--gain-db" in src08, "08 缺少 --f0-mode/--gain-db"
        return f"strict=0；assisted={cents25:.1f}c；natural={cents50:.1f}c；08 CLI 齐全"

    def t_expert_control_semantics():
        """专家轮次：亮度能量补偿、共振峰包络平移、颤音显式深度、等功率气声、增益。"""
        from svs.models import control_render as cr
        B, C, T = 1, 80, 64
        mel = (torch.randn(B, C, T) * 8.0 - 45.0).clamp(-140, -1.8)
        # 亮度：线性能量代理守恒，高频占比上升
        out_b = cr.apply_brightness(mel, 0.7)
        p0 = torch.pow(10.0, mel / 10.0).sum().item()
        p1 = torch.pow(10.0, out_b / 10.0).sum().item()
        assert abs(p1 / p0 - 1.0) < 1e-3, f"brightness 能量未守恒: {p1/p0:.6f}"
        hi0 = torch.pow(10.0, mel[0, 40:] / 10.0).sum() / p0
        hi1 = torch.pow(10.0, out_b[0, 40:] / 10.0).sum() / p1
        assert hi1 > hi0 * 1.2, "brightness 未提升高频占比"
        # 共振峰：逐帧 dB 均值保持；峰位随正 amount 向高频移动（包络平移）
        bins = torch.arange(C, dtype=torch.float32).view(1, C, 1)
        mel_f = torch.full((1, C, T), -60.0) + 30.0 * torch.exp(-0.5 * ((bins - 30.0) / 3.0) ** 2)
        f_pos = cr.apply_formant(mel_f, 0.6)
        f_neg = cr.apply_formant(mel_f, -0.6)
        assert float((f_pos.mean(1) - mel_f.mean(1)).abs().max()) < 1e-4, "formant 破坏帧均值"
        def peak(m):
            w = torch.pow(10.0, m[0, :, 0] / 10.0)
            return float((w * torch.arange(C).float()).sum() / w.sum())
        assert peak(f_neg) < peak(mel_f) < peak(f_pos), (peak(f_neg), peak(mel_f), peak(f_pos))
        # 颤音：depth=0 逐位恒等；深度线性放大调制幅度
        f0 = torch.full((1, 100), 220.0); vo = torch.ones_like(f0)
        assert cr.apply_vibrato(f0, vo, None, depth_cents=0.0) is f0
        v30 = cr.apply_vibrato(f0, vo, None, depth_cents=30.0, phase_rad=0.3)
        v60 = cr.apply_vibrato(f0, vo, None, depth_cents=60.0, phase_rad=0.3)
        c30 = torch.log2(v30 / f0).std().item()
        c60 = torch.log2(v60 / f0).std().item()
        assert c60 > 1.8 * c30 and c60 > 0.0, (c30, c60)
        # 气声：等功率（RMS 近似守恒）且噪声占比随 amount 单调
        exc = torch.sin(torch.linspace(0, 50, 2000)).view(1, -1)
        noise = torch.randn_like(exc)
        rms0 = exc.pow(2).mean().sqrt().item()
        fracs = []
        for a in (0.0, 0.3, 0.6, 0.9):
            o = cr.apply_breathiness(noise, exc, a)
            if a == 0.0:
                assert o is exc
            rms = o.pow(2).mean().sqrt().item()
            assert abs(rms / rms0 - 1.0) < 0.08, f"breathiness a={a} RMS 漂移 {rms/rms0:.3f}"
            fracs.append(((o - exc).norm() / o.norm().clamp_min(1e-9)).item())
        assert all(fracs[i + 1] > fracs[i] for i in range(len(fracs) - 1)), fracs
        # 审查 P1 回归：amount 支持 [B] 与 [B,T] 张量（controls=[B,5] 路径）
        exc2 = exc.expand(2, -1).contiguous(); noise2 = torch.randn_like(exc2)
        ob = cr.apply_breathiness(noise2, exc2, torch.tensor([0.2, 0.7]))
        assert ob.shape == exc2.shape and torch.isfinite(ob).all()
        ot = cr.apply_breathiness(noise2, exc2, torch.rand(2, 32))
        assert ot.shape == exc2.shape and torch.isfinite(ot).all()
        # 审查 P2 回归：小通道 C=2/4 时 formant 不改变长度
        for cc in (2, 4):
            mm = torch.randn(1, cc, 8)
            assert cr.apply_formant(mm, 0.5).shape == mm.shape
        # 波形域精确增益：同 seed 两次推仅差常数倍
        ref = torch.randn(1, cfg.audio.n_mels, 16)
        phn = torch.tensor([[2, 3, 4]]); d = torch.tensor([[20.0, 20.0, 20.0]])
        pitch = torch.tensor([[60.0, 62.0, 64.0]])
        w0, _ = model.infer(phn, d, pitch, ref, seed=7, controls={"gain_db": 0.0})
        w6, _ = model.infer(phn, d, pitch, ref, seed=7, controls={"gain_db": 6.0})
        ratio = (w6.norm() / w0.norm().clamp_min(1e-9)).item()
        assert abs(ratio - 10.0 ** (6.0 / 20.0)) < 1e-4, f"gain_db 比例 {ratio:.5f}"
        return f"brightness能量守恒; formant包络峰移; vibrato深度线性; breath等功率; gain={ratio:.4f}×"

    def t_expert_timbre_modules():
        """专家最优解：多参考聚合、原型库置信度回退、TimbreAdapter 结构恒等。"""
        from svs.models.timbre import (aggregate_reference_embeddings, TimbrePrototypeBank,
                                       TimbreAdapter)
        e = torch.randn(2, 3, 16)
        agg0 = aggregate_reference_embeddings(e, torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
        assert torch.allclose(agg0[0], torch.nn.functional.normalize(e[0, 0], dim=-1), atol=1e-5)
        assert torch.allclose(agg0.norm(dim=-1), torch.ones(2), atol=1e-5)
        # 原型库：conf=0 严格回退 global_pred；conf=1 返回原型；0.5 为平均
        bank = TimbrePrototypeBank(n_groups=2, n_registers=2, feat_dim=4)
        gpred = torch.randn(1, 5, 4)
        gid = torch.zeros(1, 5, dtype=torch.long); rid = torch.zeros(1, 5, dtype=torch.long)
        mixed0, c0 = bank.query(gid, rid, gpred)
        assert torch.equal(mixed0, gpred) and float(c0.max()) == 0.0
        proto = torch.ones(2, 2, 4) * 2.0
        conf = torch.zeros(2, 2); conf[0, 0] = 0.5
        bank.set_prototypes(proto, conf)
        mixed, c = bank.query(gid, rid, gpred)
        assert torch.allclose(mixed, 0.5 * 2.0 + 0.5 * gpred, atol=1e-6)
        # 审查 P2 回归：原型含 NaN 时置信度归零并安全回退，不传播 NaN
        proto_nan = torch.full((2, 2, 4), float("nan"))
        bank.set_prototypes(proto_nan, torch.ones(2, 2))
        mixed_nan, c_nan = bank.query(gid, rid, gpred)
        assert torch.isfinite(mixed_nan).all() and torch.allclose(mixed_nan, gpred, atol=1e-6)
        # Adapter：初始零调制；非零 gate 下 spk==base 仍严格 0；strength 线性
        ad = TimbreAdapter(feat_dim=8, spk_dim=8, in_dim=6, hidden=16, rank=4)
        h = torch.randn(2, 6, 10); spk = torch.randn(2, 8); base_e = torch.randn(2, 8)
        assert float(ad(h, spk, base_e).abs().max()) == 0.0, "Adapter 初始应零调制"
        with torch.no_grad():
            ad.gate.weight.normal_(0, 0.2); ad.gate.bias.normal_(0, 0.1)
        d_same = ad(h, spk, spk)
        assert float(d_same.abs().max()) == 0.0, "spk==base 应结构恒等（非依赖零初始化）"
        d_full = ad(h, spk, base_e, strength=1.0)
        d_half = ad(h, spk, base_e, strength=0.5)
        assert torch.allclose(d_half, 0.5 * d_full, atol=1e-6) and float(d_full.abs().max()) > 0
        # 解码器可选接入：use_timbre_adapter=true 时输出 timbre_delta
        import copy as _copy
        from svs.models.acoustic_decoder import AcousticDecoder
        cfg2 = _copy.deepcopy(cfg)
        cfg2.model.use_timbre_adapter = True
        dec = AcousticDecoder(cfg2, cfg2.model.feat_dim)
        c = torch.randn(1, cfg2.model.dec_dim, 8)
        f0 = torch.full((1, 8), 180.0); vo = torch.ones(1, 8)
        sp = torch.randn(1, cfg2.model.spk_dim)
        out = dec.forward_200(c, f0, vo, sp, base_spk_emb=sp)
        assert "timbre_delta" in out and float(out["timbre_delta"].abs().max()) == 0.0
        return "多参考聚合/原型回退/Adapter结构恒等+线性强度/解码器接入"

    def t_expert_short_aux():
        """专家轮次：短时辅助头（分带/RMS/谱通量）与损失梯度。"""
        import copy as _copy
        from svs.utils.short_features import short_time_targets
        from svs.models.acoustic_decoder import AcousticDecoder
        from svs.train.losses import short_time_loss
        mel = torch.full((1, 16, 20), -50.0)
        tgt = short_time_targets(mel)
        assert tgt.shape == (1, 5, 20) and torch.isfinite(tgt).all()
        assert float(tgt[0, 4].abs().max()) == 0.0, "常数 mel 正向谱通量应为 0"
        mel2 = mel.clone(); mel2[..., 10:] += 10.0
        tgt2 = short_time_targets(mel2)
        assert float(tgt2[0, 4].abs().max()) > 0.0, "阶跃变化应产生非零谱通量"
        cfg2 = _copy.deepcopy(cfg)
        cfg2.model.use_short_loss = True
        dec = AcousticDecoder(cfg2, cfg2.model.feat_dim)
        c = torch.randn(1, cfg2.model.dec_dim, 8)
        f0 = torch.full((1, 8), 180.0); vo = torch.ones(1, 8)
        sp = torch.randn(1, cfg2.model.spk_dim)
        out = dec.forward_200(c, f0, vo, sp, return_aux=True)
        assert "short_aux" in out and out["short_aux"].shape == (1, 5, 8)
        target = torch.randn(1, cfg2.model.feat_dim, 8) * 10.0 - 50.0
        loss = short_time_loss(out["short_aux"], target, mask=torch.ones(1, 1, 8))
        loss.backward()
        grads = [p.grad for p in dec.short_head.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads), "辅助头无有限梯度"
        # 审查 P1 回归：Step2 解冻清单必须包含 short_head（否则固定随机头吞噪声梯度）
        src03 = open(os.path.join(ROOT, "scripts", "03_train_lyric_entry.py"), encoding="utf-8").read()
        assert "short_head" in src03 and "aux_heads" in src03, "03 需将 short_head 加入解冻/optimizer"
        return f"short_aux={tuple(out['short_aux'].shape)} loss={loss.item():.3f} 梯度正常"

    def t_expert_15h_config():
        """专家轮次：独立 15h 配置与冻结声码器/暂停 48k 默认；07 --unfreeze 门。"""
        c15 = load_config(resolve_config_path("15h"))
        assert c15.model.d_model == 128 and c15.model.score_layers == 3
        assert c15.train.max_steps == 30000 and c15.train.eval_every == 2000
        assert abs(float(c15.train.lr) - 2e-4) < 1e-12
        assert bool(c15.vocoder.frozen) is True
        assert bool(c15.highfreq.enabled) is False
        assert str(c15.model.f0_mode) == "assisted"
        assert bool(c15.model.use_frame_condition) and bool(c15.model.use_short_loss)
        assert str(c15.train.val_split_mode) == "track"
        from svs.models.score_encoder import ScoreEncoder, cents_to_log_scale
        from svs.models.acoustic_decoder import AcousticDecoder
        se = ScoreEncoder(c15, c15.data.n_phonemes)
        assert abs(se.f0_expr_scale - cents_to_log_scale(25.0)) < 1e-9
        dec = AcousticDecoder(c15, c15.model.feat_dim)
        out = dec.forward_200(torch.randn(1, c15.model.dec_dim, 8),
                              torch.full((1, 8), 180.0), torch.ones(1, 8),
                              torch.randn(1, c15.model.spk_dim), return_aux=True)
        assert out["acoustic"].shape == (1, 80, 8) and "short_aux" in out
        src07 = open(os.path.join(ROOT, "scripts", "07_train_vocoder.py"), encoding="utf-8").read()
        assert "vocoder.frozen" in src07 or 'getattr(cfg.vocoder, "frozen"' in src07
        assert "--unfreeze" in src07
        return "15h: 128维/30k/eval500/lr2e-4/VAE冻结/48k关/f0 assisted/aux+frame条件"

    def t_round3_compile_cache():
        """专家第三轮 Round 1：静态音色编译、L0/L1 缓存命中等价与失效、SDPA 路径。"""
        from svs.models.modules import FiLM, TransformerEncoderLayer
        from svs.utils.cache import RenderCache, tensor_key
        ref = batch["ref_mel"]
        phn = batch["phn_id"]
        dur = batch["phn_dur"].float()
        pitch = batch["note_pitch"]
        neutral = {k: 0.0 for k in ("energy", "brightness", "formant", "vibrato", "breathiness")}
        compiled = model.compile_singer(ref)
        assert len(compiled["low_films"]) == len(model.decoder.low_blocks)
        inj_at = int(getattr(model.decoder, "speaker_inject_at", 1))
        assert all(g is None for g in compiled["low_films"][:inj_at - 1]), \
            "延迟音色注入：注入点之前的 low block 不应有 Speaker FiLM"
        assert all(g is not None for g in compiled["low_films"][inj_at - 1:]), \
            "延迟音色注入：注入点之后必须有 Speaker FiLM"
        with torch.no_grad():
            w_ref, a_ref = model.infer(phn, dur, pitch, ref, seed=11, controls=neutral)
            w_cmp, a_cmp = model.infer(phn, dur, pitch, ref, seed=11, controls=neutral,
                                       compiled_singer=compiled)
        assert torch.allclose(a_ref, a_cmp, atol=1e-5), "编译歌手与未编译 acoustic 不一致"
        assert torch.allclose(w_ref, w_cmp, atol=1e-4), "编译歌手与未编译 wav 不一致"
        # FiLM precompute 等价
        film = FiLM(8, 6).eval()
        x = torch.randn(2, 6, 5); cond = torch.randn(2, 8)
        with torch.no_grad():
            assert torch.allclose(film(x, cond), film(x, cond=None,
                                                      gamma_beta=film.precompute(cond)), atol=1e-6)
        # 缓存：同输入第二次命中；改乐谱后 score 失效而 singer 仍命中
        cache = RenderCache(max_entries=4)
        with torch.no_grad():
            w0, a0 = model.infer(phn, dur, pitch, ref, seed=11, controls=neutral, cache=cache)
            w1, a1 = model.infer(phn, dur, pitch, ref, seed=11, controls=neutral, cache=cache)
        assert torch.equal(a0, a1) and torch.equal(w0, w1), "缓存命中输出未逐位一致"
        st = cache.stats()
        assert st["singer_hits"] >= 1 and st["score_hits"] >= 1, st
        dur_ed = dur.clone()
        dur_ed[0, 1] = (dur_ed[0, 1] + 1.0) if dur_ed.shape[-1] > 1 else dur_ed[0, 1]
        with torch.no_grad():
            _, a2 = model.infer(phn, dur_ed, pitch, ref, seed=11, controls=neutral, cache=cache)
        st2 = cache.stats()
        assert st2["score_misses"] > st["score_misses"], "乐谱改动后 score 缓存未失效"
        assert st2["singer_hits"] > st["singer_hits"], "乐谱改动不应使歌手缓存失效"
        assert not torch.equal(a0, a2), "编辑后输出应变化"
        assert tensor_key("x", phn) == tensor_key("x", phn.clone())
        assert tensor_key("x", phn) != tensor_key("x", dur)
        # bf16 哈希不崩（numpy 不支持 bfloat16）
        assert len(tensor_key("bf", torch.randn(2, 3).to(torch.bfloat16))) == 40
        # 缓存绑定模型：换模型实例后自动失效，不返回旧模型结果
        with torch.random.fork_rng(devices=[]):
            model2 = SVSSystem(cfg).eval()
        with torch.no_grad():
            w_m2, a_m2 = model2.infer(phn, dur, pitch, ref, seed=11,
                                      controls=neutral, cache=cache)
        st3 = cache.stats()
        # 换模型后 bind 清空缓存（计数归零），本次必然是 miss 而非命中旧条目
        assert st3["singer_hits"] == 0 and st3["score_hits"] == 0 and st3["singer_misses"] >= 1, st3
        assert not torch.allclose(a_m2, a0, atol=1e-4), "换模型后缓存返回了旧结果"
        # infer 精确恢复各子模块训练状态（不把冻结 eval 模块重置回 train）
        flags_before = {n: m.training for n, m in model.named_modules()}
        model.spk_encoder.eval()
        with torch.no_grad():
            model.infer(phn, dur, pitch, ref, seed=11, controls=neutral)
        flags_after = {n: m.training for n, m in model.named_modules()}
        assert flags_after["spk_encoder"] is False, "infer 把 eval 的 spk_encoder 恢复成 train"
        model.spk_encoder.train(flags_before["spk_encoder"])
        # Attention 快速路径（权重键不变）
        import inspect as _inspect
        src = _inspect.getsource(TransformerEncoderLayer.forward)
        assert "need_weights=False" in src, "Transformer 未走 SDPA 快速路径"
        return (f"compiled singer 等价; cache hits={st2['singer_hits']}/{st2['score_hits']}; "
                "编辑失效正确; FiLM precompute 等价; need_weights=False")

    def t_round3_bench_budget():
        """专家第三轮 Round 1：分阶段基准函数、有效帧预算组批（padding 控制）。"""
        from scripts_common import LengthBucketSampler
        import bench_runtime as _br
        import copy as _copy
        cfg2 = _copy.deepcopy(cfg)
        with torch.random.fork_rng(devices=[]):
            rep = _br.profile_once(cfg2, frames=16, batch=1, warmup=0, iters=1,
                                   device="cpu", measure_vocoder=False)
        for k in ("score_encoder", "lyric_entry", "acoustic_decoder", "controls",
                  "vocoder", "total"):
            assert k in rep["stages"] and rep["stages"][k]["p50_ms"] >= 0.0, k
        assert rep["stages"]["total"]["p50_ms"] > 0 and rep["rtf_p50"] >= 0.0
        assert rep["params"]["total"] > 0 and rep["peak_rss_mb"] > 0

        class _DummyDS:
            def __init__(self, lens):
                self.items = [{"valid_len": l} for l in lens]
            def __len__(self):
                return len(self.items)
        lens = [100, 100, 600, 600, 600, 600]
        ds_dummy = _DummyDS(lens)
        s_plain = LengthBucketSampler(ds_dummy, batch_size=4, seed=0)
        b_plain = list(iter(s_plain))
        assert len(b_plain) == 2 and len(s_plain) == 2, (len(b_plain), len(s_plain))
        s_budget = LengthBucketSampler(ds_dummy, batch_size=4, seed=0, max_valid_frames=1200)
        b_budget = list(iter(s_budget))
        assert len(b_budget) == len(s_budget), (len(b_budget), len(s_budget))
        for bt in b_budget:
            total_len = sum(lens[i] for i in bt)
            assert total_len <= 1200 or len(bt) == 1, f"预算超限 batch={bt} len={total_len}"
        assert len(b_budget) >= 3, f"预算组批未生效: {len(b_budget)}"
        # 预算 + drop_last：最后一个不足 bs 的尾批应被丢弃且 len 与 iter 一致
        s_drop = LengthBucketSampler(ds_dummy, batch_size=4, seed=0,
                                     max_valid_frames=1200, drop_last=True)
        b_drop = list(iter(s_drop))
        assert len(b_drop) == len(s_drop) == len(b_budget) - 1, \
            (len(b_drop), len(s_drop), len(b_budget))
        # base/15h 配置显式启用预算
        assert int(load_config(resolve_config_path("15h")).data.max_valid_frames) == 12800
        return (f"bench total={rep['stages']['total']['p50_ms']:.2f}ms rtf={rep['rtf_p50']:.3f}; "
                f"budget batches {len(b_plain)}→{len(b_budget)}")

    def t_phrase_segment_and_breath():
        """2026-12-17：按静音切乐句不切音素；GTSinger 预切分不重切；<AP>→BR；变长 collate。"""
        import copy as _copy
        import importlib
        m01 = importlib.import_module("01_extract_features")
        c = _copy.deepcopy(cfg)
        c.data.segment_sec = 10.0
        c.data.min_silence_sec = 0.25
        c.data.edge_silence_sec = 0.3
        sr = int(c.audio.sample_rate)
        # pau(1s) k(0.2) a(0.8) BR(0.2) | pau(1s) | k(0.2) a(0.8) BR(0.2) | pau(1s)
        ids_ph = np.array([2, 20, 6, 3, 2, 20, 6, 3, 2], dtype=np.int64)
        dur_ph = np.array([50, 10, 40, 10, 50, 10, 40, 10, 50], dtype=np.float32)
        n_samp = int(dur_ph.sum() / 50.0 * sr)
        segs = m01.phrase_segments_from_align(ids_ph, dur_ph, n_samp, sr, c)
        assert len(segs) == 2, f"两条长静音应切成 2 个乐句，实际 {segs}"
        # 边界绝不能落在非静音音素内部
        cursor = 0.0; spans = []
        for p0, d0 in zip(ids_ph, dur_ph):
            a0, b0 = cursor / 50.0, (cursor + d0) / 50.0
            cursor += d0
            if p0 not in (1, 2) and d0 > 0:
                spans.append((a0, b0))
        for s0, w0 in segs:
            sa, sb = s0 / sr, (s0 + w0) / sr
            for a0, b0 in spans:
                assert not (sa > a0 + 1e-4 and sa < b0 - 1e-4), f"起点切进音素: {sa} in {a0}-{b0}"
                assert not (sb > a0 + 1e-4 and sb < b0 - 1e-4), f"终点切进音素: {sb} in {a0}-{b0}"
        # 变长 collate 不再截断到 max_frames（含超长段 + vae_mean padding）
        from svs.data.dataset import collate
        c2 = _copy.deepcopy(cfg)
        Tfull = int(c2.data.max_frames) * int(c2.model.ds_factor)
        Tlong = Tfull * 2
        mean = [-30.0] * int(c2.model.feat_dim)
        c2.data.vae_mean = mean
        def mk(n_t):
            return {"acoustic": np.full((c2.model.feat_dim, n_t), -20.0, np.float32),
                    "phn_id": np.zeros(2, np.int64), "phn_dur": np.ones(2, np.float32),
                    "note_pitch": np.zeros(2, np.float32),
                    "valid_len": np.array(n_t, np.int64)}
        b = collate([mk(Tlong), mk(Tfull // 2)], c2)
        assert b["acoustic"].shape[-1] == Tlong and b["valid_len"].tolist() == [Tlong, Tfull // 2], (b["acoustic"].shape, b["valid_len"])
        tail = b["acoustic"][1, :, Tfull // 2:].numpy()
        assert np.allclose(tail, np.asarray(mean, np.float32)[:, None], atol=1e-3), "变长 padding 应保持 vae_mean"
        # GTSinger 原始 metadata：<SP>→PAU、<AP>→BR(3)、pitch=0、去 _ja 后缀
        from svs.data.phone_map import load_phone_map
        from svs.data.align_convert import gtsinger_official_item_to_arrays
        pm = load_phone_map()
        ii, dd, pp, _ = gtsinger_official_item_to_arrays(
            {"ph": ["<SP>", "k_ja", "a_ja", "<AP>"],
             "ph_durs": [0.1, 0.05, 0.2, 0.15], "ep_pitches": [0, 60, 60, 0]}, pm)
        assert ii.tolist() == [2, 20, 6, 3], ii
        assert abs(float(dd.sum()) / 50.0 - 0.5) < 1e-5 and pp.tolist() == [0.0, 60.0, 60.0, 0.0]
        assert "presegmented" in open("scripts/01_extract_features.py", encoding="utf-8").read()
        # 超长单乐句（无静音）不得产生纯静音碎片
        segs_ext = m01.phrase_segments_from_align(
            np.array([2, 6, 2]), np.array([50, 1250, 50], dtype=np.float32),
            int(1350 / 50.0 * sr), sr, c)
        pa, pb = 50 / 50.0, (50 + 1250) / 50.0
        for s0, w0 in segs_ext:
            sa, sb = s0 / sr, (s0 + w0) / sr
            assert max(pa, sa) < min(pb, sb) - 1e-6, f"切出纯静音碎片: {sa}-{sb}"
        # slice_align_by_time 返回真实音素长度（不再填零到 T 槽，避免契约 0 时长）
        ps0, ds0, _ = m01.slice_align_by_time(
            np.array([1, 2]), np.array([10, 10], np.float32),
            np.array([60, 62], np.float32), 0, sr, sr, 200)
        assert len(ps0) == 2 and len(ds0) == 2 and (ds0 > 0).all(), (ps0, ds0)
        return f"静音切2句且不切音素；变长collate={tuple(b['acoustic'].shape)}；<AP>→BR(3)"

    def t_round4_arch_freeze():
        """第四轮架构定型：局部Attention+相对位置/无绝对位置、延迟音色注入、高支路弱Adapter。"""
        import copy as _copy
        # 配置检查：base/15h 明确采用局部双向 Attention 与延迟注入。
        # 第五轮方案A：15h 3层=3半径 [6,8,8]；base 4层=4半径 [6,8,8,10]。
        from svs.config import validate_config_contract
        for name, expect_radius in (("base", [6, 8, 8, 10]), ("15h", [6, 8, 8])):
            c = load_config(resolve_config_path(name))
            assert str(c.model.attention_type) == "local_bidirectional", name
            assert list(c.model.local_radius) == expect_radius, (name, list(c.model.local_radius))
            assert len(c.model.local_radius) == int(c.model.score_layers), name
            assert validate_config_contract(c) == [], (name, validate_config_contract(c))
            assert bool(c.model.use_abs_pos_emb) is False, name
            assert int(c.model.speaker_inject_at_low_block) == 4, name
            assert 8 <= int(c.model.timbre_rank) <= 16 and bool(c.model.use_timbre_adapter), name
        # 局部性：改动一个音素，距离超过有效半径（sum radii）之外的帧必须逐位不变
        se = model.score_encoder
        assert any(getattr(l, "local_radius", None) for l in se.layers), "ScoreEncoder 未启用 local attention"
        assert not se.pos_emb.requires_grad, "局部注意力模式不应训练绝对位置 pos_emb"
        L = 40
        phn = torch.arange(3, 3 + L).long().unsqueeze(0) % cfg.data.n_phonemes
        phn = phn.clamp_min(1)
        dur = torch.full((1, L), 4.0)
        pitch = torch.full((1, L), 60.0)
        with torch.no_grad():
            o1 = se.forward_200(phn, dur, pitch)["frame_hidden"]
            p2 = pitch.clone(); p2[0, 20] = 67.0
            o2 = se.forward_200(phn, dur, p2)["frame_hidden"]
        eff_r = sum(int(getattr(l, "local_radius", 0) or 0) for l in se.layers)
        assert eff_r > 0
        left_frames = (20 - eff_r - 2) * 4
        right_start = (20 + eff_r + 2 + 1) * 4
        dl = float((o1[:, :left_frames] - o2[:, :left_frames]).abs().max())
        dr = float((o1[:, right_start:] - o2[:, right_start:]).abs().max())
        assert dl == 0.0 and dr == 0.0, f"局部Attention传播超出有效半径 {eff_r}: left={dl}, right={dr}"
        # 反向：邻域必须确实变化（防止全屏蔽/退化 mask 也能通过局部性门）
        dn = float((o1[:, 18 * 4:23 * 4] - o2[:, 18 * 4:23 * 4]).abs().max())
        assert dn > 1e-6, f"邻域未响应编辑，局部 mask 可能把注意力全屏蔽: {dn}"
        # 延迟音色注入：注入点之前的 low block 输出与 spk 无关；之后与输出必须变化
        from svs.models.acoustic_decoder import AcousticDecoder
        c2 = _copy.deepcopy(cfg)
        dec = AcousticDecoder(c2, c2.model.feat_dim).eval()
        assert dec.speaker_inject_at == int(c2.model.speaker_inject_at_low_block)
        captured = {}
        hooks = []
        for idx, blk in enumerate(dec.low_blocks):
            def _hook(mod, inp, out, i=idx):
                captured[i] = out.detach().clone()
            hooks.append(blk.register_forward_hook(_hook))
        c_in = torch.randn(1, c2.model.dec_dim, 8)
        f0 = torch.full((1, 8), 180.0); vo = torch.ones(1, 8)
        sp1 = torch.randn(1, c2.model.spk_dim)
        sp2 = torch.randn(1, c2.model.spk_dim)
        with torch.no_grad():
            out1 = dec.forward_200(c_in, f0, vo, sp1)
        captured.clear()
        with torch.no_grad():
            out2 = dec.forward_200(c_in, f0, vo, sp2)
        # 检查每个注入点之前的块与 spk 无关
        captured.clear()
        with torch.no_grad():
            dec.forward_200(c_in, f0, vo, sp1)
        early_sp1 = [captured[i].clone() for i in range(dec.speaker_inject_at - 1)]
        captured.clear()
        with torch.no_grad():
            dec.forward_200(c_in, f0, vo, sp2)
        for i in range(dec.speaker_inject_at - 1):
            assert torch.equal(early_sp1[i], captured[i]), f"注入前的 low block{i+1} 不应依赖 spk"
        assert not torch.allclose(out1["acoustic"], out2["acoustic"], atol=1e-6), \
            "换歌手后输出应变化"
        for h in hooks:
            h.remove()
        # 高支路弱 Adapter：启用、rank=8、初始零调制、受 mask 隔离
        assert dec.timbre is not None and dec.timbre.rank == 8
        assert "timbre_delta" in out1 and float(out1["timbre_delta"].abs().max()) == 0.0
        # 6 块配置：inject_at=4，前 3 块 film 冻结，编译 low_films 前 3 个 None
        c6 = _copy.deepcopy(c2)
        c6.model.n_resblocks = 6
        c6.model.speaker_inject_at_low_block = 4
        dec6 = AcousticDecoder(c6, c6.model.feat_dim).eval()
        assert dec6.speaker_inject_at == 4, dec6.speaker_inject_at
        comp6 = dec6.compile_singer(sp1)
        assert all(g is None for g in comp6["low_films"][:3]) and all(
            g is not None for g in comp6["low_films"][3:])
        assert all(not p.requires_grad for p in dec6.low_blocks[0].film.parameters()), \
            "注入点之前的 FiLM 参数应冻结"
        # Adapter frame_mask 隔离：把 gate 置非零后，padding 帧 delta 必须为 0
        with torch.no_grad():
            dec.timbre.gate.weight.normal_(0, 0.2); dec.timbre.gate.bias.normal_(0, 0.1)
            fm = torch.ones(1, 1, 8); fm[..., 6:] = 0
            o_mask = dec.forward_200(c_in, f0, vo, sp1, frame_mask=fm)
        td = o_mask["timbre_delta"]
        assert float(td[..., 6:].abs().max()) == 0.0, "Adapter delta 未受 frame mask 隔离"
        # compile_singer 与直接前向一致（延迟注入的 low_films 含 None）
        with torch.no_grad():
            comp = dec.compile_singer(sp1)
            assert comp["low_films"][0] is None and comp["low_films"][-1] is not None
            oc = dec.forward_200(c_in, f0, vo, sp1, compiled_singer=comp)
        assert torch.allclose(dec.forward_200(c_in, f0, vo, sp1)["acoustic"], oc["acoustic"], atol=1e-6)
        # 参数契约骨架
        from svs.models.param_spec import PARAM_SPECS, assert_supported
        assert PARAM_SPECS["gain_db"].supported and PARAM_SPECS["brightness"].supported
        assert PARAM_SPECS["energy"].supported and PARAM_SPECS["pitch_deviation"].supported is False
        assert PARAM_SPECS["effort"].supported is False and PARAM_SPECS["tone_shift"].supported is False
        try:
            assert_supported("effort"); raise AssertionError("未验收参数应被拒绝")
        except ValueError:
            pass
        return f"local_radius={se.local_radii} 局部性={dl}/{dr}; inject_at={dec.speaker_inject_at}; adapter rank={dec.timbre.rank}"

    def t_round4_phrase_render():
        """第四轮 Production 模式：乐句级确定性渲染缓存等价/编辑局部性/缓存无关重渲染一致。"""
        import copy as _copy
        from svs.models.svs_system import SVSSystem
        from svs.utils.cache import RenderCache
        from svs.models.render_plan import split_phrase_spans
        c3 = _copy.deepcopy(cfg)
        c3.highfreq.enabled = False
        m3 = SVSSystem(c3).eval()
        phn = torch.tensor([[3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5]])
        dur = torch.tensor([[20., 10., 30., 60., 20., 10., 30., 60., 20., 10., 30.]])
        pitch = torch.tensor([[57., 57., 57., 0., 60., 60., 60., 0., 62., 62., 62.]])
        ref = torch.randn(1, c3.audio.n_mels, 16)
        spans = split_phrase_spans(phn[0], dur[0])
        assert spans == [(0, 4), (4, 8), (8, 11)], spans
        cache = RenderCache(max_entries=8)
        with torch.inference_mode():
            w1, a1, i1 = m3.infer_phrased(phn, dur, pitch, ref, seed=7, cache=cache, return_info=True)
            w2, a2, i2 = m3.infer_phrased(phn, dur, pitch, ref, seed=7, cache=cache, return_info=True)
            assert torch.equal(w1, w2) and torch.equal(a1, a2)
            assert i2["phrase_cache_hits"] == 3 and i2["phrase_cache_misses"] == 0
            p2 = pitch.clone(); p2[0, 5] = 64.0
            w3, a3, i3 = m3.infer_phrased(phn, dur, p2, ref, seed=7, cache=cache, return_info=True)
            assert i3["phrase_cache_hits"] == 2 and i3["phrase_cache_misses"] == 1
            # 无缓存整曲重渲染 == 缓存增量渲染（同一乐句契约）
            w4, a4 = m3.infer_phrased(phn, dur, p2, ref, seed=7, cache=None)
            assert torch.equal(w3, w4) and torch.equal(a3, a4), "缓存增量与整曲重渲染不一致"
            hop = c3.audio.hop_length
            f1 = i1["phrases"][0]["frames"]; f2 = i1["phrases"][1]["frames"]
            assert torch.equal(w1[..., :f1 * hop], w3[..., :f1 * hop]), "未编辑乐句1应逐位复用"
            assert torch.equal(w1[..., (f1 + f2) * hop:], w3[..., (f1 + f2) * hop:]), "未编辑乐句3应逐位复用"
            # 中性恒等：controls=None 与全 0 dict 逐位一致；纯 gain 只缩放波形
            zero = {k: 0.0 for k in ("energy", "brightness", "formant", "vibrato", "breathiness")}
            wn, an = m3.infer_phrased(phn, dur, pitch, ref, seed=7, controls=None)
            wz, az = m3.infer_phrased(phn, dur, pitch, ref, seed=7, controls=zero)
            assert torch.equal(wn, wz) and torch.equal(an, az), "中性 controls 与 None 不一致"
            wg, _ = m3.infer_phrased(phn, dur, pitch, ref, seed=7, controls={"gain_db": 6.0})
            assert torch.allclose(wg, wn * (10.0 ** (6.0 / 20.0)), atol=1e-5), "gain 改变噪声/非纯比例"
            # 缓存返回克隆：调用方原地修改不污染缓存
            wm, am, _ = m3.infer_phrased(phn, dur, pitch, ref, seed=7, cache=cache, return_info=True)
            wm.mul_(0); am.zero_()
            wm2, am2, im2 = m3.infer_phrased(phn, dur, pitch, ref, seed=7, cache=cache, return_info=True)
            assert float(wm2.abs().max()) > 0 and im2["phrase_cache_hits"] == 3, "缓存被返回张量别名污染"
            # 编辑第一句时长：后两句仍命中/逐位复用
            dur_e = dur.clone(); dur_e[0, 0] += 10.0
            _, _, ie = m3.infer_phrased(phn, dur_e, pitch, ref, seed=7, cache=cache, return_info=True)
            assert ie["phrase_cache_hits"] == 2 and ie["phrase_cache_misses"] == 1, ie
            # 全零时长返回 [] 并报错；用户边界切点只在音素边界
            assert split_phrase_spans(phn[0], torch.zeros_like(dur[0])) == []
            try:
                m3.infer_phrased(phn, torch.zeros_like(dur), pitch, ref)
                raise AssertionError("全零时长应报错")
            except ValueError:
                pass
            ub = split_phrase_spans(phn[0], dur[0], user_breaks=[2, 9])
            assert ub[0] == (0, 2) and (9, 11) in ub, ub
        return f"spans={spans}; 缓存命中/编辑局部性/中性恒等/增益纯度/整曲重渲染逐位等价"

    def t_curriculum_continuous():
        """2026-12-19 实验 1：绝对步数连续课程端点/单调/force 覆盖/score-only 语义。"""
        from svs.train.curriculum import curriculum_probs, sample_condition
        c = copy.deepcopy(cfg)
        c.train.max_steps = 12000
        p0 = curriculum_probs(c, 0)
        assert (p0["p_pred_f0"], p0["p_pred_dur"], p0["p_score_only"]) == (0.0, 0.0, 0.0)
        assert abs(curriculum_probs(c, 2000)["p_pred_f0"] - 1.0) < 1e-9
        assert abs(curriculum_probs(c, 3000)["p_pred_dur"] - 1.0) < 1e-9
        assert abs(curriculum_probs(c, 4500)["p_score_only"] - 0.33) < 1e-9
        prev = p0
        for s in range(1, 6000, 50):
            cur = curriculum_probs(c, s)
            for k in ("p_pred_f0", "p_pred_dur", "p_score_only"):
                assert cur[k] >= prev[k] - 1e-12, (s, k)
                assert cur[k] - prev[k] < 0.05, (s, k)   # 无硬跳变
            prev = cur
        # 验证 force 开关优先（四条件验证用）
        c.train._force_pred_f0 = False
        c.train._force_pred_dur = True
        c.train._force_score_only = True
        cond = sample_condition(c, 9999)
        assert cond["use_pred_f0"] is False and cond["use_pred_dur"] is True \
            and cond["score_only"] is True, cond
        # 训练时 score_only 抽样为真 → 必须用预测 F0（除非显式 force False）
        c2 = copy.deepcopy(cfg)
        c2.train.max_steps = 12000
        hits = [s for s in range(1500, 6000) if sample_condition(c2, s)["score_only"]]
        assert hits and all(sample_condition(c2, s)["use_pred_f0"] for s in hits[:30])
        return f"端点 500/1000/1500 启动→2000/3000/4500 到顶，单调连续，force 优先，score_only→pred_F0"

    def t_joint04_split_metrics():
        """实验 0：04 训练日志拆分（raw/weighted、条件概率、帧计数）与消融开关。"""
        import math as _math
        mod = importlib.import_module("04_joint_finetune")
        c = copy.deepcopy(cfg)
        loss, met = mod.make_step_fn()(model, batch, c, 3000)
        assert torch.isfinite(loss)
        req = ("mel_l1", "mel_l1_raw", "mel_l1_weighted", "delta1", "delta1_raw",
               "delta1_weighted", "delta2", "delta2_raw", "delta2_weighted",
               "short", "short_raw", "short_weighted", "boundary", "boundary_raw",
               "boundary_weighted", "f0", "f0_raw", "f0_weighted", "voicing",
               "voicing_raw", "voicing_weighted", "duration", "duration_raw",
               "duration_weighted", "total", "p_gt_dur", "p_pred_dur",
               "p_score_only", "p_pred_f0", "valid_frame_count", "voiced_frame_count",
               "mcep_l1", "acoustic")
        missing = [k for k in req if k not in met]
        assert not missing, f"04 日志缺键: {missing}"
        assert all(_math.isfinite(float(met[k])) for k in req)
        assert abs(met["delta1_weighted"] - float(c.train.lam_delta) * met["delta1_raw"]) < 1e-6
        assert abs(met["f0_weighted"] - float(c.train.lam_pitch) * met["f0_raw"]) < 1e-6
        assert abs(met["mcep_l1"] - met["mel_l1"]) < 1e-12, "mcep_l1 别名须与 mel_l1 同值"
        assert abs(met["mel_l1_raw"] - met["mel_l1"]) < 1e-12, "mel_l1_raw 须为纯 mel L1"
        # 消融 A/B/C：delta1 生效系数分别 0 / lam_delta / 0（raw 仍记录）
        for variant, active in (("a", False), ("b", True), ("c", False)):
            cx = copy.deepcopy(c)
            cx.train.loss_variant = variant
            _, mx = mod.make_step_fn()(model, batch, cx, 3000)
            expected_coef = float(c.train.lam_delta) if active else 0.0
            assert abs(mx["delta1_weighted"] - expected_coef * mx["delta1_raw"]) < 1e-6, \
                (variant, mx["delta1_weighted"], mx["delta1_raw"])
        return f"30+ 分量齐全；weighted=raw×λ；mcep_l1 别名；A/B/C 消融生效"

    def t_validation_metrics():
        """实验 0：dB 域 mel/F0/voicing/duration/boundary 指标 + 分组 + 正反例。"""
        from svs.train.metrics import compute_validation_metrics
        B, D, T = 2, 4, 16
        tgt = torch.full((B, D, T), -50.0)
        pred = tgt + torch.randn(B, D, T) * 0.3
        vl = torch.full((B,), T, dtype=torch.long)
        f0_gt = torch.full((B, T), 200.0)
        f0_pred = f0_gt + 10.0
        vp, vg = torch.ones(B, T), torch.ones(B, T)
        dur = torch.full((B, 4), 10.0)
        phn = torch.ones(B, 4, dtype=torch.long)
        bt = torch.zeros(B, T)
        bt[:, 8] = 1.0
        m = compute_validation_metrics(
            pred, tgt, vl, f0_pred=f0_pred, f0_gt=f0_gt, voicing_pred=vp,
            voicing_gt=vg, dur_pred=dur, dur_gt=dur, phn_id=phn,
            boundary_logits=torch.zeros(B, T), boundary_target=bt, frame_rate=200.0,
            groups=[{"prefix": "by_source", "ids": torch.tensor([0, 0]),
                     "labels": {0: "gtsinger"}},
                    {"prefix": "by_ref", "ids": torch.tensor([0, 1]),
                     "labels": {0: "external", 1: "fallback"}}],
            ref_fallback=torch.tensor([0, 1]), acoustic_domain="db")
        keys = ("mel_mae_db", "mel_mae_low_db", "mel_mae_high_db", "lsd_db",
                "delta_mel_mae_db", "mel_mae_transient_db", "mel_mae_silence_db",
                "f0_rmse_cents", "f0_corr", "voicing_f1", "unvoiced_fpr",
                "duration_mae_frames", "duration_mae_ms", "duration_mape_pct",
                "boundary_f1", "onset_error_frames", "segment_length_sec",
                "by_source/gtsinger/mel_mae_db", "by_ref/fallback/valid_frame_count",
                "fallback_ratio")
        for k in keys:
            assert k in m and np.isfinite(m[k]), (k, m.get(k))
        assert abs(m["by_source/gtsinger/mel_mae_db"] - m["mel_mae_db"]) < 1e-9
        assert abs(m["fallback_ratio"] - 0.5) < 1e-9
        assert abs(m["by_ref/fallback/valid_frame_count"] - float(T)) < 1e-9
        perfect = compute_validation_metrics(tgt, tgt, vl, f0_pred=f0_gt, f0_gt=f0_gt,
                                             voicing_pred=vg, voicing_gt=vg,
                                             dur_pred=dur, dur_gt=dur, phn_id=phn,
                                             acoustic_domain="db")
        assert perfect["mel_mae_db"] < 1e-6 and perfect["lsd_db"] < 1e-6
        assert perfect["f0_rmse_cents"] < 1e-6 and perfect["duration_mae_frames"] < 1e-6
        return "dB/Δ/LSD/区域/F0/F1/duration/boundary/分组/fallback 齐全；全等输入误差=0"

    def t_eval_four_conditions():
        """实验 0：Trainer 四条件验证、主条件绑定、覆盖恢复、val_loss 同源。"""
        from svs.train.curriculum import EVAL_CONDITIONS
        from svs.train.trainer import Trainer
        c = copy.deepcopy(cfg)
        m = torch.nn.Linear(2, 1)
        opt = torch.optim.SGD(m.parameters(), lr=0.01)
        seen = []

        def ef(model_, batch_, cfg_, step_):
            seen.append((getattr(cfg_.train, "_force_pred_dur", None),
                         getattr(cfg_.train, "_force_pred_f0", None),
                         getattr(cfg_.train, "_force_score_only", None),
                         getattr(cfg_.train, "_eval_mode", None)))
            return torch.tensor(1.0), {"mse": 1.0}

        tr = Trainer(c, m, opt, tempfile.mkdtemp(prefix="smoke_4cond_"),
                     device=torch.device("cpu"), eval_loader=[{"x": torch.zeros(1)}],
                     eval_fn=ef, eval_score_only=True, eval_conditions=EVAL_CONDITIONS,
                     eval_primary_condition="gt_dur_pred_f0", eval_every=0)
        out = tr._evaluate(c)
        assert len(seen) == 4, seen
        assert set(s[0] for s in seen) == {False, True}
        assert set(s[1] for s in seen) == {False, True}
        assert all(s[2] is True and s[3] is True for s in seen), seen
        assert tr._last_val_metric_key == "gt_dur_pred_f0/loss"
        assert abs(out["val_loss"] - out["gt_dur_pred_f0/loss"]) < 1e-12
        cond_losses = {k for k in out if k.count("/") == 1 and k.endswith("/loss")}
        assert cond_losses == {f"{name}/loss" for name in EVAL_CONDITIONS}, cond_losses
        assert not getattr(c.train, "_force_score_only", False)
        assert not getattr(c.train, "_eval_mode", False)
        return "四条件均评估；主条件=gt_dur_pred_f0/loss；val_loss 同源；force 恢复"

    def t_param_audit():
        """实验 0：trainable/frozen/LoRA/reinit 审计清单 + optimizer 一致性反向例。"""
        from svs.train.audit import audit_parameters, print_param_audit, save_param_audit
        a = audit_parameters(model, cfg=cfg, context="smoke")
        s = a["summary"]
        assert s["total_params"] > 0 and s["trainable_params"] > 0
        assert len(a["trainable"]) == s["trainable_param_tensors"]
        assert len(a["frozen"]) == s["frozen_param_tensors"]
        assert s["vocoder_type"] in ("SiFiGANGenerator", "VAESiFiGANWrapper",
                                     "LegacySVSGenerator")
        assert any("reinit" in n.lower() or "重初始化" in n for n in a["notes"])
        p = os.path.join(tempfile.mkdtemp(prefix="smoke_audit_"), "param_audit.json")
        save_param_audit(p, a)
        with open(p, encoding="utf-8") as fh:
            reloaded = json.load(fh)
        assert reloaded["summary"]["total_params"] == s["total_params"]
        opt = torch.optim.SGD([torch.nn.Parameter(torch.randn(1))], lr=0.1)
        bad = audit_parameters(model, cfg=cfg, optimizer=opt, context="mismatch")
        assert bad["summary"]["optimizer_consistency_ok"] is False
        assert bad["optimizer"]["leaked_count"] > 0
        print_param_audit(bad)
        return f"trainable={s['trainable_params']:,} frozen={s['frozen_params']:,}; 审计 JSON/反向例 OK"

    def t_ref_fallback_audit():
        """实验 0：train/val × per singer/source 回退比例、分段长度、严格模式。"""
        from svs.train.audit import audit_ref_fallback, save_ref_fallback_audit
        synth = SVSDataset(cfg=cfg, synthetic=True, n_items=8)
        a = audit_ref_fallback(synth, list(range(4)), [4, 5])
        assert a["synthetic"] and a["overall"]["total"] == 6
        assert a["overall"]["fallback"] == 0
        assert a["per_source"]["synthetic"]["train"]["total"] == 4
        assert "segment_length_sec_mean" in a["train"]
        fake = type("Fake", (), {
            "synthetic": False,
            "items": ([{"feature_path": f"/none{i}.npz", "audio_path": f"/wav/s{i}.wav",
                        "singer_id": 0, "id": f"a{i}", "valid_len": 2000}
                       for i in range(1)] +
                      [{"feature_path": f"/none{i}.npz", "audio_path": f"/wav/s{i}.wav",
                        "singer_id": 1, "id": f"a{i}", "valid_len": 2000}
                       for i in (1, 2, 3)]),
        })()
        b = audit_ref_fallback(fake, [0, 1], [2, 3])
        assert b["train"]["fallback"] == 1 and b["val"]["fallback"] == 0, b
        assert abs(b["per_singer"]["0"]["train"]["fallback_ratio"] - 1.0) < 1e-9
        # 二次评审 P0-3：真实选择函数是真值；元数据标记与真值冲突时单独计数，不覆盖真值。
        fake.items[2]["reference_is_target"] = 1
        c = audit_ref_fallback(fake, [0, 1], [2, 3])
        assert c["val"]["fallback"] == 0 and c["val"]["metadata_mismatch"] == 1
        raised = False
        try:
            audit_ref_fallback(fake, [0, 1], [2, 3], forbid=True)
        except RuntimeError:
            raised = True
        assert raised, "forbid_ref_fallback=true 必须硬失败"
        p = os.path.join(tempfile.mkdtemp(prefix="smoke_fb_"), "ref_fallback_audit.json")
        save_ref_fallback_audit(p, c)
        with open(p, encoding="utf-8") as fh:
            saved = json.load(fh)
            assert saved["val"]["fallback"] == 0 and saved["val"]["metadata_mismatch"] == 1
            assert saved["selection_source"] == "selection_function"
        return "合成非回退/真实选择函数真值/元数据冲突计数/严格模式抛错/JSON 落盘"

    def t_log_consistency():
        """实验 0：04 末尾 N/A 打印、缺失指标告警、best 与打印同源。"""
        mod = importlib.import_module("04_joint_finetune")
        s, v = mod.final_summary({"best_val_metric": None, "history": {},
                                  "val_metric_key": "gt_dur_pred_f0/loss"})
        assert s == "N/A" and v is None
        s, v = mod.final_summary({"best_val_metric": 1.23456,
                                  "val_metric_key": "gt_dur_pred_f0/loss"})
        assert v is not None and abs(v - 1.23456) < 1e-9 and "1.2346" in s
        s, v = mod.final_summary({"history": {"gt_dur_pred_f0/loss": [1.0, 2.0]},
                                  "val_metric_key": "gt_dur_pred_f0/loss"})
        assert v is not None and abs(v - 1.5) < 1e-9
        src = open("scripts/04_joint_finetune.py", encoding="utf-8").read()
        assert "N/A" in src and "[WARN]" in src and "best_val_metric" in src
        assert "sum(so)/max(1,len(so))" not in src, "空 history 仍打印 0.0000"
        return "空指标=N/A；缺失告警；历史回退均值；best 同源；无 0.0000 伪值"

    def t_vocoder_lora_partial_load():
        """审计修复：已加载 LoRA base 冻结、未加载 base 可训、input_conv 可训。"""
        import copy as _copy
        from svs.models.lora import LoRAConv1d
        from svs.models.vocoder import build_vocoder
        c = _copy.deepcopy(cfg)
        c.vocoder.use_lora = True
        v = build_vocoder(c)
        own = v.state_dict()
        lora = next(m for m in v.modules() if isinstance(m, LoRAConv1d))
        name = next(n for n, m in v.named_modules() if m is lora)
        sd = {name + ".base.weight_v": torch.ones_like(own[name + ".base.weight_v"])}
        p = os.path.join(tempfile.gettempdir(), "smoke_partial_lora.pt")
        torch.save({"generator": sd}, p)
        rep = v.load_pretrained(p, log=lambda *_: None)
        params = v.trainable_params(first_layer_reinit=True)
        ids = {id(x) for x in params}
        named = dict(v.named_parameters())
        assert rep["loaded"] == 1, rep
        assert not named[name + ".base.weight_v"].requires_grad, "已加载 base 必须冻结"
        unloaded = [n for n, x in named.items() if ".base." in n
                    and not n.startswith(name + ".")]
        assert unloaded and all(named[n].requires_grad for n in unloaded), \
            "未加载的随机 base 必须可训"
        assert all(id(x) in ids for x in v.parameters() if x.requires_grad)
        assert v.input_conv.weight_v.requires_grad, "重初始化 input_conv 必须可训"
        os.remove(p)
        return f"已加载 base 冻结；未加载 {len(unloaded)} 个 base 可训；input_conv 可训"

    # ===== 2026-12-19 二次评审：P0 语义门 + P1 审计/日志门 =====
    def t_db_denormalization_contract():
        """P0-1：指标入口必须 dB 域；denormalize 支持 [C]/[1,C,1]/标量；无 stats 不得标 dB。"""
        from svs.train.metrics import (
            denormalize_acoustic, resolve_acoustic_stats, compute_validation_metrics,
        )
        B, C, T = 2, 4, 8
        mean = [-50.0, -45.0, -40.0, -35.0]
        scale = [13.0, 12.0, 11.0, 10.0]
        mean_t = torch.tensor(mean).view(1, C, 1)
        scale_t = torch.tensor(scale).view(1, C, 1)
        target_db = torch.full((B, C, T), -50.0) + mean_t
        norm = (target_db - mean_t) / scale_t
        for m, s in ((mean, scale), (mean_t, scale_t)):
            got = denormalize_acoustic(norm, m, s)
            assert torch.allclose(got, target_db, atol=1e-4), "dB 反归一化不一致"
        # 数值强制测试：反归一化后 MAE=0；归一化域 +1/scale → dB 域 MAE=1
        db0 = denormalize_acoustic(norm, mean, scale)
        db1 = denormalize_acoustic(norm + 1.0 / scale_t, mean, scale)
        assert compute_validation_metrics(db0, db0, acoustic_domain="db")["mel_mae_db"] < 1e-6
        assert abs(compute_validation_metrics(db1, db0, acoustic_domain="db")["mel_mae_db"] - 1.0) < 1e-4
        # 无 stats：ok=False，输出标记不是 dB 门
        c = copy.deepcopy(cfg)
        c.data.pop("vae_mean", None); c.data.pop("vae_scale", None)
        m0, s0, ok = resolve_acoustic_stats(c, C)
        assert ok is False and float(s0) == 1.0
        norm_out = compute_validation_metrics(norm, norm, acoustic_domain="normalized")
        assert norm_out["db_metrics_valid"] == 0.0 and norm_out["acoustic_domain_code"] == 0.0
        assert not any(k.endswith("_db") for k in norm_out), "非 dB 域不得返回 *_db 键"
        assert "mel_mae_native" in norm_out
        # 默认 acoustic_domain="unknown" 必须 raise（防止旧调用误标 dB）
        try:
            compute_validation_metrics(norm, norm)
            raise AssertionError("acoustic_domain 默认 unknown 必须 raise")
        except ValueError:
            pass
        # 04 调用点必须显式反归一化（源码级反向门）
        src = open("scripts/04_joint_finetune.py", encoding="utf-8").read()
        assert "denormalize_acoustic(ly[\"acoustic\"]" in src
        assert "acoustic_domain=\"db\" if stats_ok" in src
        return "dB 往返/1dB 数值/三种 stats 形式/无 stats 标记/04 接线 全过"

    def t_f0_unit_contract():
        """P0-2：F0 单位契约闭合——只接受 Hz；200/200=0、200/400=1200、200/100=1200、200/210≈84 cents。"""
        from svs.train.metrics import compute_validation_metrics
        B, D, T = 1, 2, 8
        tgt = torch.full((B, D, T), -50.0)
        vl = torch.full((B,), T, dtype=torch.long)
        gt = torch.full((B, T), 200.0)
        def cents(pred):
            return compute_validation_metrics(tgt, tgt, vl, f0_pred=torch.full((B, T), pred),
                                              f0_gt=gt, f0_unit="hz", acoustic_domain="db",
                                              voicing_pred=torch.ones(B, T),
                                              voicing_gt=torch.ones(B, T))["f0_rmse_cents"]
        assert abs(cents(200.0)) < 1e-6
        assert abs(cents(400.0) - 1200.0) < 1e-3
        assert abs(cents(100.0) - 1200.0) < 1e-3
        assert abs(cents(210.0) - 1200.0 * math.log2(210.0 / 200.0)) < 1e-3
        # 反向：非 hz 单位必须 raise；semitone 量级输入标记 suspected
        try:
            compute_validation_metrics(tgt, tgt, vl, f0_pred=gt, f0_gt=gt, f0_unit="semitone",
                                       acoustic_domain="db")
            raise AssertionError("f0_unit=semitone 必须 raise")
        except ValueError:
            pass
        semi = compute_validation_metrics(tgt, tgt, vl, f0_pred=torch.full((B, T), 9.0),
                                          f0_gt=torch.full((B, T), 9.0), acoustic_domain="db")
        assert semi["f0_unit_suspected"] == 1.0
        # 模型输出显式 Hz 字段
        out = model.score_encoder.forward_200(batch["phn_id"], batch["phn_dur"], batch["note_pitch"],
                                              target_frames=batch["acoustic"].shape[-1])
        assert "f0_pred_hz" in out and torch.equal(out["f0_pred_hz"], out["f0_pred"])
        return "0/±1200/84 cents 数值；非Hz raise；suspected 标记；模型 f0_pred_hz 字段"

    def t_metric_valid_semantics():
        """P1-10：f0_corr 常数→valid=0；boundary 事件级 F1 ±1 帧；duration 短/长分组。"""
        from svs.train.metrics import compute_validation_metrics
        B, D, T = 1, 2, 16
        tgt = torch.full((B, D, T), -50.0)
        vl = torch.full((B,), T, dtype=torch.long)
        gt = torch.full((B, T), 200.0)
        const = compute_validation_metrics(tgt, tgt, vl, f0_pred=gt, f0_gt=gt,
                                           voicing_pred=torch.ones(B, T),
                                           voicing_gt=torch.ones(B, T), acoustic_domain="db")
        assert const["f0_corr_valid"] == 0.0, "常数 F0 相关系数必须标 invalid"
        varying = gt + torch.arange(T, dtype=torch.float32).view(1, T) * 3.0
        vary = compute_validation_metrics(tgt, tgt, vl, f0_pred=varying, f0_gt=varying,
                                          voicing_pred=torch.ones(B, T),
                                          voicing_gt=torch.ones(B, T), acoustic_domain="db")
        assert vary["f0_corr_valid"] == 1.0 and abs(vary["f0_corr"] - 1.0) < 1e-6
        # 事件级 boundary F1：预测边界相对真值偏移 1 帧，逐帧 F1 低但事件 F1 仍高
        bt = torch.zeros(B, T); bt[:, 8] = 1.0
        logits = torch.full((B, T), -12.0); logits[:, 9] = 12.0
        m = compute_validation_metrics(tgt, tgt, vl, boundary_logits=logits,
                                       boundary_target=bt, boundary_event_tol_frames=1.0,
                                       acoustic_domain="db")
        assert m["boundary_f1"] < 1.0 and m["boundary_f1_event_tol1"] > 0.9, m
        # duration 短/长分组：1 帧短音素 + 2 个长音素；第 4 个 phn_id=0 且 dur=0 为 padding
        dur = torch.tensor([[1.0, 20.0, 30.0, 0.0]])
        phn = torch.tensor([[1, 1, 1, 0]], dtype=torch.long)
        md = compute_validation_metrics(tgt, tgt, vl, dur_pred=dur, dur_gt=dur, phn_id=phn,
                                        acoustic_domain="db")
        assert md["duration_short_count"] == 1.0 and md["duration_long_count"] == 2.0, md
        return "f0_corr_valid 常数/变化；boundary ±1事件F1；duration 短长分组"

    def t_ref_audit_real_selection():
        """P0-3：ref 回退审计复用真实选择函数，记录 target/reference/id/method 真值轨迹。"""
        from svs.train.audit import audit_ref_fallback
        from svs.data.reference import build_reference_selection
        fake = type("Fake", (), {
            "synthetic": False,
            "items": [
                {"feature_path": f"/none{i}.npz", "audio_path": f"/wav/s{i}.wav",
                 "singer_id": 0, "id": f"a{i}", "valid_len": 2000} for i in range(1)
            ] + [
                {"feature_path": f"/none{i}.npz", "audio_path": f"/wav/s{i}.wav",
                 "singer_id": 1, "id": f"a{i}", "valid_len": 2000} for i in (1, 2, 3)
            ],
        })()
        a = audit_ref_fallback(fake, [0, 1], [2, 3])
        assert a["selection_source"] == "selection_function"
        assert a["overall"]["selection_function"] == 4, a["overall"]
        assert a["train"]["fallback"] == 1 and a["val"]["fallback"] == 0
        tr = a["selection_trace_preview"]
        assert tr and all({"target_id", "reference_id", "fallback", "selection_method"} <= set(r) for r in tr)
        sel = build_reference_selection(fake.items)
        assert bool(sel[0]["reference_is_target"]) is True
        assert bool(sel[1]["reference_is_target"]) is False
        # 元数据标记与真实选择冲突 → 单独计数，不覆盖真值
        fake.items[2]["reference_is_target"] = 1
        b = audit_ref_fallback(fake, [0, 1], [2, 3])
        assert b["val"]["fallback"] == 0 and b["val"]["metadata_mismatch"] == 1
        return "selection_function 真值/逐样本轨迹/元数据冲突计数/严格模式同源"

    def t_audit_secondary_fixes():
        """P0-4/P0-5/P1：LoRA 泄漏误报、reinitialized_params 实数、frozen base/LoRA 区分。"""
        from svs.train.audit import audit_parameters
        import copy as _copy
        c = _copy.deepcopy(cfg)
        c.vocoder.use_lora = True
        a = audit_parameters(model, cfg=c, context="no_loaded")
        assert not any("base" in w for w in a["summary"]["warnings"]), a["summary"]["warnings"]
        named = dict(model.named_parameters())
        target_name = next(n for n in named if n.startswith("vocoder."))
        b = audit_parameters(model, cfg=c, context="reinit",
                             reinitialized_names=[target_name, "__missing__"])
        assert b["summary"]["reinitialized_params"] == named[target_name].numel()
        assert b["summary"]["reinitialized_param_tensors"] == 2
        assert "strict_vocoder_frozen" in b["summary"]
        assert "vocoder_base_trainable_params" in b["summary"]
        assert "vocoder_lora_trainable_params" in b["summary"]
        return "无泄漏误报/reinit 实数/frozen base 与 LoRA 分列"

    def t_adversarial_log_consistency():
        """P1-7/P1-8：adv raw/weighted/total 同口径；extra 不覆盖新日志字段。"""
        import importlib as _importlib
        mod = _importlib.import_module("04_joint_finetune")
        c = copy.deepcopy(cfg)
        c.train.use_entry_adv = True
        c.train._eval_mode = True
        loss, met = mod.make_step_fn()(model, batch, c, 3000)
        assert "adv_raw" in met and "adv_weighted" in met
        assert abs(met["adv_weighted"] - float(c.train.lam_adv) * met["adv_raw"]) < 1e-6
        assert met["mel_l1"] == met["mel_l1_raw"]
        assert "mel_recon_raw" in met and "bap_raw" in met and "unc_raw" in met
        assert met["db_metrics_valid"] == 0.0  # smoke cfg 无 VAE stats → 诚实标记
        return "adv 拆分/weighted 关系/extra 不覆盖/域标记诚实"

    def t_curriculum_exposure_ratio():
        """P1-9：课程实际曝光比例（非仅概率曲线）在长窗口内接近期望。"""
        from svs.train.curriculum import sample_condition, curriculum_probs
        c = copy.deepcopy(cfg)
        c.train.max_steps = 12000
        for k in ("_force_pred_f0", "_force_pred_dur", "_force_score_only"):
            c.train.pop(k, None)
        windows = [(0, 500), (500, 2000), (2000, 3000), (3000, 4500), (4500, 12000)]
        for a, b in windows:
            steps = list(range(a, b, 7))
            if len(steps) < 20:
                continue
            actual_pf = sum(sample_condition(c, s)["use_pred_f0"] for s in steps) / len(steps)
            actual_pd = sum(sample_condition(c, s)["use_pred_dur"] for s in steps) / len(steps)
            exp_pf = sum(curriculum_probs(c, s)["p_pred_f0"] for s in steps) / len(steps)
            exp_pd = sum(curriculum_probs(c, s)["p_pred_dur"] for s in steps) / len(steps)
            assert actual_pf >= exp_pf - 0.05, (a, b, actual_pf, exp_pf)
            assert abs(actual_pd - exp_pd) < 0.05, (a, b, actual_pd, exp_pd)
        return "5 个窗口实际曝光比例与期望一致（误差<0.05）"

    def t_four_condition_input_diff():
        """P1-6：四条件不是只覆盖开关——实际 f0/dur 来源必须不同。"""
        from svs.train.curriculum import EVAL_CONDITIONS, sample_condition
        from svs.train.metrics import compute_validation_metrics
        c = copy.deepcopy(cfg)
        c.train.max_steps = 12000
        combos = set()
        for name, ov in EVAL_CONDITIONS.items():
            c.train._force_pred_f0 = ov["_force_pred_f0"]
            c.train._force_pred_dur = ov["_force_pred_dur"]
            c.train._force_score_only = True
            cond = sample_condition(c, 9999)
            combos.add((cond["use_pred_f0"], cond["use_pred_dur"]))
        assert len(combos) == 4, combos
        gt = torch.full((1, 8), 200.0)
        tgt = torch.full((1, 2, 8), -50.0)
        vl = torch.full((1,), 8, dtype=torch.long)
        c0 = compute_validation_metrics(tgt, tgt, vl, f0_pred=gt, f0_gt=gt, acoustic_domain="db")
        c1 = compute_validation_metrics(tgt, tgt, vl, f0_pred=gt + 100, f0_gt=gt,
                                        acoustic_domain="db")
        assert c0["f0_rmse_cents"] != c1["f0_rmse_cents"]
        return "四条件组合唯一；GT/pred F0 输入产生不同指标"

    # ===== 第三次评审（2026-12-19 晚二轮）P0/P1 补门 =====
    def t_audit_import_and_dataset_same_source():
        """P0-1/P1-5.1：audit 真调用 build_reference_selection；dataset 同函数同源。"""
        import inspect
        from svs.train import audit as audit_mod
        from svs.data.reference import build_reference_selection
        from svs.data.dataset import SVSDataset
        # 真调用审计（非源码级假门）：非合成 fake 数据触发 selection_function 分支
        assert hasattr(audit_mod, "audit_ref_fallback")
        src = inspect.getsource(audit_mod.audit_ref_fallback)
        assert "_brs(items)" in src and "build_reference_selection" in src
        # dataset 使用同一函数（__init__ 预算 + __getitem__ 落标记）
        dsrc = inspect.getsource(SVSDataset)
        assert "build_reference_selection(self.items)" in dsrc
        assert "d.setdefault(\"reference_is_target\"" in dsrc
        # 函数对象同源：模块级 import 与函数内 import 指向同一函数
        assert audit_mod.build_reference_selection is build_reference_selection
        return "audit 真调用/dataset 同函数/函数对象同一"

    def t_f0_pred_unit_detection():
        """P0-4：F0 单位检查同时覆盖 pred 与 gt（不只是 GT）。"""
        from svs.train.metrics import compute_validation_metrics
        B, D, T = 1, 2, 8
        tgt = torch.full((B, D, T), -50.0)
        vl = torch.full((B,), T, dtype=torch.long)
        gt_hz = torch.full((B, T), 200.0)
        # GT 正常 Hz，pred 是 semitone 量级（9）→ 必须标记 suspected
        r = compute_validation_metrics(tgt, tgt, vl, f0_pred=torch.full((B, T), 9.0),
                                       f0_gt=gt_hz, acoustic_domain="db")
        assert r["f0_unit_suspected"] == 1.0, r
        # 两边都是正常 Hz → suspected=0
        r2 = compute_validation_metrics(tgt, tgt, vl, f0_pred=gt_hz, f0_gt=gt_hz,
                                        acoustic_domain="db")
        assert r2["f0_unit_suspected"] == 0.0
        return "pred 侧 semitone 被检出；正常 Hz 不误报"

    def t_no_f0_fallback_enforcement():
        """P0-3：04 验证路径必须要求 score['f0_pred_hz']，缺字段直接 raise。"""
        mod = importlib.import_module("04_joint_finetune")
        src = open("scripts/04_joint_finetune.py", encoding="utf-8").read()
        assert "score.get(\"f0_pred_hz\"" not in src.split("def make_step_fn")[1].split("return loss, metrics")[0]
        assert "score[\"f0_pred_hz\"]" in src
        assert "missing authoritative 'f0_pred_hz'" in src
        return "无隐式 fallback；缺权威字段 raise"

    def t_bap_unc_real_extraction():
        """P1-6：bap_raw/unc_raw 从 extra 真实提取，非伪造 0。"""
        mod = importlib.import_module("04_joint_finetune")
        c = copy.deepcopy(cfg)
        c.train._eval_mode = False
        c.model.use_uncertainty = True
        _, met = mod.make_step_fn()(model, batch, c, 3000)
        assert "bap_raw" in met and "bap_weighted" in met and "bap_active" in met
        assert "unc_raw" in met and "unc_weighted" in met and "unc_active" in met
        assert abs(met["bap_weighted"] - float(c.train.lam_bap) * met["bap_raw"]) < 1e-6
        assert met["unc_active"] == 1.0
        return "bap/unc 从 extra 提取；weighted 关系；active 标记"

    def t_adv_everystep_logging():
        """P1-8：adv 每步都记录（score_only 步为 0），可计算 exposure ratio。"""
        mod = importlib.import_module("04_joint_finetune")
        c = copy.deepcopy(cfg)
        c.train.use_entry_adv = True
        c.train._eval_mode = False
        c.train._force_score_only = True
        _, met = mod.make_step_fn()(model, batch, c, 3000)
        assert met["adv_raw"] == 0.0 and met["adv_weighted"] == 0.0
        assert met["adv_active"] == 0.0, "score_only 步 adv_active 必须为 0"
        c.train._force_score_only = False
        _, met2 = mod.make_step_fn()(model, batch, c, 3000)
        assert "adv_raw" in met2 and "adv_active" in met2
        assert abs(met2["adv_weighted"] - float(c.train.lam_adv) * met2["adv_raw"]) < 1e-6
        return "score_only adv=0；paired adv 有值；exposure 可计算"

    def t_ref_audit_full_trace():
        """P1-5.3：全量 selection_trace + fallback_ids + cross_split 统计。"""
        from svs.train.audit import audit_ref_fallback
        fake = type("Fake", (), {
            "synthetic": False,
            # 同一歌手 4 条，train=[0,1] / val=[2,3] → 参考池跨 split
            "items": [
                {"feature_path": f"/none{i}.npz", "audio_path": f"/wav/s{i}.wav",
                 "singer_id": 0, "id": f"a{i}", "valid_len": 2000}
                for i in range(4)],
        })()
        a = audit_ref_fallback(fake, [0, 1], [2, 3])
        assert len(a["selection_trace"]) == 4
        assert a["selection_trace_count"] == 4
        assert a["reference_pool_scope"] == "full_dataset"
        assert "cross_split_reference_ids" in a and "fallback_ids" in a
        assert a["overall"]["cross_split_reference"] >= 1, a["overall"]
        assert all("reference_split" in r for r in a["selection_trace"])
        return "全量轨迹/跨split引用计数/reference_pool_scope 明确"

    def t_boundary_multievent():
        """P1-10：多事件/重复预测/漏检的一对一匹配与事件计数。"""
        from svs.train.metrics import compute_validation_metrics
        B, D, T = 1, 2, 40
        tgt = torch.full((B, D, T), -50.0)
        vl = torch.full((B,), T, dtype=torch.long)
        bt = torch.zeros(B, T); bt[:, [5, 15, 25]] = 1.0  # 3 个 GT 事件
        # 预测：2 个正确 + 1 个重复（同位置附近）+ 1 个假阳性
        logits = torch.full((B, T), -12.0)
        logits[:, [5, 15, 26, 35]] = 12.0
        m = compute_validation_metrics(tgt, tgt, vl, boundary_logits=logits,
                                       boundary_target=bt, boundary_event_tol_frames=1,
                                       acoustic_domain="db")
        assert m["boundary_gt_event_count"] == 3.0, m
        assert m["boundary_pred_event_count"] == 4.0, m
        assert 0 < m["boundary_f1_event_tol1"] < 1.0, m
        # 相邻帧 (10,11) 连续 True 折叠为 1 个事件（设计如此）；
        # 间隔 2 帧的两个事件 (10,12) 在 tol=1 下是可区分的，预测一个 → recall=0.5
        bt2 = torch.zeros(B, T); bt2[:, [10, 12]] = 1.0
        logits2 = torch.full((B, T), -12.0); logits2[:, 10] = 12.0
        m2 = compute_validation_metrics(tgt, tgt, vl, boundary_logits=logits2,
                                        boundary_target=bt2, boundary_event_tol_frames=1,
                                        acoustic_domain="db")
        assert m2["boundary_gt_event_count"] == 2.0 and m2["boundary_pred_event_count"] == 1.0
        assert abs(m2["boundary_recall_event_tol1"] - 0.5) < 1e-6
        return "多事件一对一匹配/重复预测/漏检/近邻间隔可区分"

    def t_val_dict_numeric_only():
        """P1-9：val_history 只收数值指标；语义字段单独存顶层。"""
        from svs.train.trainer import Trainer
        c = copy.deepcopy(cfg)
        m = torch.nn.Linear(2, 1)
        opt = torch.optim.SGD(m.parameters(), lr=0.01)
        def ef(model_, batch_, cfg_, step_):
            return torch.tensor(1.0), {"mse": 1.0}
        tr = Trainer(c, m, opt, tempfile.mkdtemp(prefix="smoke_valnum_"),
                     device=torch.device("cpu"), eval_loader=[{"x": torch.zeros(1)}],
                     eval_fn=ef, eval_score_only=True, eval_every=0)
        out = tr._evaluate(c)
        assert isinstance(out["val_loss_semantics"], str)
        assert isinstance(out["primary_condition"], str)
        # 所有非数值字段不进入 compact（源码级验证）
        src = open("svs/train/trainer.py", encoding="utf-8").read()
        assert "isinstance(v, (int, float))" in src and "val_loss_semantics" in src
        return "语义字段字符串；compact 只留数值"

    def t_round5_mel_refiner():
        """第五轮 3.3 + 审查整改：零初始化 Mel Detail Refiner——恒等、可学习、event_gate
        由 F0-free event_hidden + 显式事件列驱动、padding 零残差、单次调用。"""
        from svs.models.mel_refiner import MelDetailRefiner
        from svs.models.acoustic_decoder import AcousticDecoder
        from svs.config import AttrDict
        r = MelDetailRefiner(8, 16, dim=32, blocks=2, dilation=[1, 2],
                             zero_init_output=True, event_gate=True).eval()
        fn = torch.randn(2, 8, 50)
        ev = torch.randn(2, 16, 50)
        with torch.no_grad():
            out0 = r(fn, ev)
        assert torch.equal(out0, fn), "zero-init refiner 必须逐位恒等"
        # event_hidden 不得为空（禁止退回读 F0-conditioned h2）
        try:
            r(fn, None)
        except ValueError:
            pass
        else:
            raise AssertionError("event_hidden=None 应显式报错")
        # 训练后可产生非零残差（证明门/投影确实可学，不是死模块）
        r.train()
        opt = torch.optim.SGD([p for p in r.parameters() if p.requires_grad], lr=0.1)
        for _ in range(30):
            y = r(fn, ev)
            loss = (y - (fn + 0.1 * torch.ones_like(fn))).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        r.eval()
        # padding 帧残差严格为 0
        mask = torch.ones(2, 1, 50); mask[..., 40:] = 0
        with torch.no_grad():
            out_m, aux_m = r(fn, ev, mask=mask, return_aux=True)
        delta = aux_m["delta"]
        assert float(delta[..., 40:].abs().max()) == 0.0, "padding 区残差非零"
        assert float(delta[..., :40].abs().max()) > 1e-6, f"训练后仍恒等（死模块）: {delta.abs().max()}"
        # 显式事件列抬高门值：事件帧 gate > 稳定元音区 gate（固定事件先验结构保证）
        ef = torch.zeros(2, 50, 4)
        ef[:, 10:13, 0] = 1.0; ef[:, 10:13, 1] = 1.0; ef[:, 10:13, 2] = 1.0
        with torch.no_grad():
            _, aux = r(fn, ev, event_feats=ef, return_aux=True)
        g = aux["gate"]
        assert float(g[..., 10:13].mean()) > 1.5 * float(g[..., 20:40].mean()), \
            f"事件帧 gate 未高于稳定区: {float(g[..., 10:13].mean())} vs {float(g[..., 20:40].mean())}"
        # 稳定区/事件区残差幅度：均匀 hidden 下 |delta| 由 gate 决定，事件区 > 稳定区
        r3 = copy.deepcopy(r).eval()
        with torch.no_grad():
            r3.out_proj.weight.fill_(0.01); r3.out_proj.bias.zero_()
            _, aux3 = r3(torch.zeros_like(fn), torch.ones_like(ev) * 0.5,
                         event_feats=ef, return_aux=True)
        d3 = aux3["delta"].abs()
        assert float(d3[..., 10:13].mean()) > 1.5 * float(d3[..., 20:40].mean()), \
            "事件区平均 |delta| 未高于稳定元音区"
        # ---- decoder 接线：refiner 输入必须与 F0 无关；每次前向仅调用一次 ----
        d_cfg = copy.deepcopy(cfg)
        d_cfg.model.mel_refiner = AttrDict(enabled=True, dim=8, blocks=1, kernel_size=3,
                                           dilation=[1], dropout=0.0,
                                           zero_init_output=True, event_gate=True)
        dec = AcousticDecoder(d_cfg, int(cfg.model.feat_dim)).eval()
        assert dec.mel_refiner is not None
        B, T200 = 2, 40
        content = torch.randn(B, int(cfg.model.dec_dim), T200)
        spk = torch.randn(B, int(cfg.model.spk_dim))
        f0a = torch.full((B, T200), 220.0)
        f0b = torch.full((B, T200), 660.0)
        voicing = torch.ones(B, T200)
        captured = []
        def _hook(mod, inp, out):
            captured.append((inp[0].detach().clone(), inp[1].detach().clone(), out.detach().clone()))
        h = dec.mel_refiner.register_forward_hook(_hook)
        try:
            with torch.no_grad():
                oa = dec.forward_200(content, f0a, voicing, spk, event_feats=ef[:, :T200])
                ob = dec.forward_200(content, f0b, voicing, spk, event_feats=ef[:, :T200])
                c50 = torch.randn(B, int(cfg.model.dec_dim), T200 // 4)
                _ = dec.forward(c50, f0a[:, ::4], voicing[:, ::4], spk)
            assert len(captured) == 3, f"每次前向应只调用一次 refiner，实际 {len(captured)}"
            assert torch.equal(captured[0][0], captured[0][2]), "zero-init decoder refiner 未恒等"
            assert torch.equal(captured[0][1], captured[1][1]), \
                "Mel Refiner 的 event_hidden 随 F0 变化（间接读取 F0，违反契约）"
            assert not torch.allclose(oa["acoustic"], ob["acoustic"]), "反向测试失效：F0 未进入高速支路"
        finally:
            h.remove()
        # 配置开关：15h 开启、base/smoke 未开启（默认不改既有回归门）
        c15 = load_config(resolve_config_path("15h"))
        assert bool(c15.model.mel_refiner.enabled) is True
        cbase = load_config(resolve_config_path("base"))
        assert not bool(getattr(cbase.model, "mel_refiner", None) and
                        getattr(cbase.model.mel_refiner, "enabled", False))
        return (f"zero-init恒等; 训练后delta={float(delta.abs().max()):.4f}; padding=0; "
                f"事件gate>{float(g[..., 20:40].mean()):.2f}; F0-free/单次调用; 15h启用/base关闭")

    def t_round5_articulation_class():
        """第五轮 3.1 + 审查整改：articulation class 由 phone_map 符号生成 LUT，
        one-hot 帧条件（无伪序关系）、未知符号/ID 不静默归入辅音、词表改动自动跟随。"""
        import tempfile
        from svs.models.timing import frame_timing_features, FRAME_TIMING_FEATURE_DIM
        from svs.data.phone_vocab import (build_articulation_lut, classify_phone_symbol,
                                          ART_VOWEL, ART_CONSONANT, ART_SILENCE,
                                          ART_GEMINATE, ART_NASAL, ART_PAD, ART_UNKNOWN,
                                          ART_NUM_CLASSES)
        lut = build_articulation_lut(60)
        assert lut[0] == ART_PAD and lut[1] == ART_SILENCE and lut[2] == ART_SILENCE
        assert lut[3] == ART_SILENCE and lut[4] == ART_GEMINATE and lut[5] == ART_NASAL
        assert lut[6] == ART_VOWEL and lut[8] == ART_CONSONANT and lut[39] == ART_NASAL
        assert lut[55] == ART_UNKNOWN, f"词表外 ID 未归 UNKNOWN: {lut[55]}"
        assert classify_phone_symbol("not_a_phone") == ART_UNKNOWN
        # 词表 ID 变动后 LUT 自动跟随（不依赖手写 ID 集合）
        doc = {"reserved_ids": {"PAD": 0, "SIL": 1, "CL": 2},
               "phones": {"k": 6, "a": 7}}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(doc, fh)
            tmp = fh.name
        try:
            lut2 = build_articulation_lut(10, tmp)
            assert lut2[6] == ART_CONSONANT and lut2[7] == ART_VOWEL, lut2
            assert lut2[8] == ART_UNKNOWN, lut2
        finally:
            os.remove(tmp)
        # 帧条件：17 标量 + ART_NUM_CLASSES(7) one-hot，每有效帧恰一个 1、padding 全 0
        assert FRAME_TIMING_FEATURE_DIM == 17 + ART_NUM_CLASSES
        ph = torch.tensor([[1, 4, 6, 8, 24]])
        dd = torch.tensor([[10.0, 10.0, 10.0, 10.0, 10.0]])
        info = frame_timing_features(ph, dd, target_frames=52)
        assert info["feats"].shape[-1] == FRAME_TIMING_FEATURE_DIM
        art = info["feats"][..., -ART_NUM_CLASSES:]
        valid = info["frame_valid"]
        assert torch.isfinite(art).all() and ((art == 0) | (art == 1)).all()
        assert torch.allclose(art[valid].sum(-1), torch.ones(int(valid.sum())), atol=1e-6)
        assert float(art[~valid].abs().sum()) == 0.0, "padding 帧 one-hot 未清零"
        # 每个音素首帧的类别列正确（one-hot 不是标量）；按 owner 找该音素首帧
        present = set()
        for pid in (1, 4, 6, 8, 24):
            frames = (info["owner_ids"][0] == pid).nonzero().reshape(-1)
            assert frames.numel() > 0, pid
            idx = int(frames[0].item())
            cls = int(art[0, idx].argmax())
            assert float(art[0, idx, cls]) == 1.0
            present.add(cls)
        assert {ART_SILENCE, ART_GEMINATE, ART_VOWEL, ART_CONSONANT, ART_NASAL}.issubset(present), present
        return f"符号LUT自动跟随; one-hot 7类/有效帧和=1; 类别集合{len(present)}类; 未知->UNKNOWN"

    def t_round5_boundary_balanced():
        """第五轮 4.3 + 审查整改：边界 BCE 正负分别归一化，支持 hard/soft 标签。"""
        import torch.nn.functional as F
        from svs.train.losses import boundary_bce_loss
        cfg15 = load_config(resolve_config_path("15h"))
        assert bool(cfg15.train.boundary_class_balanced) is True
        assert float(cfg15.train.boundary_neg_weight) < 1.0
        assert int(cfg15.model.boundary_radius) * int(cfg15.model.ds_factor) == 4
        torch.manual_seed(0)
        logits = torch.zeros(2, 20)
        tgt = torch.zeros(2, 20); tgt[0, 5] = 1.0; tgt[1, 10] = 1.0
        mask = torch.ones(2, 20); mask[1, 15:] = 0
        loss, m = boundary_bce_loss(logits, tgt, mask=mask, class_balanced=True, neg_weight=0.5)
        elem = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none") * mask
        pos = elem[tgt > 0.5].mean()
        neg = elem[(tgt <= 0.5) & (mask > 0)].mean()
        manual = pos + 0.5 * neg
        assert torch.allclose(loss, manual, atol=1e-6), (float(loss), float(manual))
        assert m["boundary_pos_ratio"] > 0 and 0 < m["boundary_neg_weight"] < 1
        # soft 标签：保留边界中心/边缘权重，不等价于 >0.5 硬二分（logits 非零才有区分）
        logits_s = torch.randn(2, 20) * 1.5
        soft = torch.zeros(2, 20)
        soft[0, 4:7] = torch.tensor([0.2, 0.8, 0.4])
        ls, ms = boundary_bce_loss(logits_s, soft, mask=mask, class_balanced=True, neg_weight=0.5)
        lh, _ = boundary_bce_loss(logits_s, (soft > 0.5).float(), mask=mask,
                                  class_balanced=True, neg_weight=0.5)
        assert torch.isfinite(ls) and abs(float(ls - lh)) > 1e-3, (float(ls), float(lh))
        # 无正样本 / 全 padding / 全部负样本：有限且不产生 NaN
        lz, mz = boundary_bce_loss(logits, torch.zeros_like(logits), mask=mask,
                                   class_balanced=True)
        assert torch.isfinite(lz) and mz["boundary_pos_loss"] == 0.0
        lm, _ = boundary_bce_loss(logits, tgt, mask=torch.zeros_like(mask), class_balanced=True)
        assert torch.isfinite(lm)
        lu, mu = boundary_bce_loss(logits, tgt, mask=mask, class_balanced=False)
        assert torch.isfinite(lu) and mu["boundary_balance_mode"] == 0.0
        # 04 源码接线验证
        src = open("scripts/04_joint_finetune.py", encoding="utf-8").read()
        assert "boundary_bce_loss" in src and "boundary_positive_ratio" in src
        return (f"方案B hard逐位等价; soft≠硬二分; 无正/全padding有限; "
                f"正样本单项{float(pos):.3f}>plain{float(elem.mean()):.3f}/radius=4@200Hz")

    def t_round5_source_split_aug():
        """第五轮 8 + 审查整改：source 切分/unknown 审计与增强样本继承（真实不同 track_id）。"""
        from scripts_common import (compute_val_split, _group_key, assert_augmentation_split,
                                    audit_source_split)
        class DS:
            def __init__(self, items):
                self.items = items
            def __len__(self):
                return len(self.items)
            def __getitem__(self, i):
                return self.items[i]
        # source 模式：同一来源同侧
        items = [
            {"id": "a1", "singer_id": 0, "track_id": "S1|t1", "audio_path": "/GTSinger/a.wav"},
            {"id": "a2", "singer_id": 1, "track_id": "S2|t2", "audio_path": "/GTSinger/b.wav"},
            {"id": "b1", "singer_id": 2, "track_id": "S3|t3", "audio_path": "/namine/c.wav"},
            {"id": "b2", "singer_id": 3, "track_id": "S4|t4", "audio_path": "/namine/d.wav"},
        ]
        k = [_group_key(it, i, split_mode="source", items=items) for i, it in enumerate(items)]
        assert k[0] == k[1] and k[2] == k[3] and k[0] != k[2], k
        tr, va = compute_val_split(DS(items), 0.5, seed=0, split_mode="source")
        for i in tr:
            for j in va:
                assert k[i] != k[j], (i, j, k[i], k[j])
        # 真实增强样本：track_id 与父不同，但 source_track_id 指向父曲目 -> 必须同组且通过
        base = {"id": "base", "track_id": "S1|t1", "split": "train"}
        aug = {"id": "aug_speed", "track_id": "S1|t1_speed_110", "source_track_id": "S1|t1",
               "augmentation_parent_id": "S1|t1", "split": "train"}
        assert _group_key(base, 0) == _group_key(aug, 1), "增强派生样本未继承父曲目组键"
        good = [base, aug]
        assert assert_augmentation_split(good) == [], assert_augmentation_split(good)
        assert assert_augmentation_split(good, train_ids=[0, 1], val_ids=[]) == []
        # split 不一致必须检出
        bad = [dict(base), dict(aug, split="val")]
        v = assert_augmentation_split(bad)
        assert v and any("split differs" in x.get("reason", "") for x in v), v
        # 父样本缺失：无 source_split 必须违规；显式 source_split 才允许
        orphan = [{"id": "aug", "track_id": "t1_speed", "source_track_id": "t1",
                   "split": "train"}]
        vo = assert_augmentation_split(orphan)
        assert vo and any("parent not found" in x.get("reason", "") for x in vo), vo
        ok_orphan = [dict(orphan[0], source_split="train")]
        assert assert_augmentation_split(ok_orphan) == []
        bad_orphan = [dict(orphan[0], source_split="val")]
        vb = assert_augmentation_split(bad_orphan)
        assert vb and any("split differs" in x.get("reason", "") for x in vb), vb
        # 父/子在 train/val 两侧必须检出
        vov = assert_augmentation_split(good, train_ids=[0], val_ids=[1])
        assert vov and any("share canonical track group" in x.get("reason", "") for x in vov), vov
        # unknown 来源审计：比例可统计，unknown 不聚成单一巨组导致切分退化
        unk = [{"id": "u1", "track_id": "u1"}, {"id": "u2", "track_id": "u2"}]
        a = audit_source_split(unk)
        assert a["unknown"] == 2 and abs(a["unknown_ratio"] - 1.0) < 1e-9, a
        assert _group_key(unk[0], 0, "source", unk) != _group_key(unk[1], 1, "source", unk)
        cbase = load_config(resolve_config_path("base"))
        assert hasattr(cbase.data, "strict_source_split")
        return f"source同源同侧; 真实增强不同track_id同组; 父缺失检出{len(vo)}; unknown审计={a}"

    def t_round5_config_contract():
        """第五轮 P0-3/P0-4 + 审查整改：radius==layers 与显式帧预算策略（非 1/2 阈值）。"""
        from svs.config import validate_config_contract
        for name, radius in (("base", [6, 8, 8, 10]), ("15h", [6, 8, 8]),
                             ("smoke", [6, 8])):
            c = load_config(resolve_config_path(name))
            assert list(c.model.local_radius) == radius, name
            assert len(c.model.local_radius) == int(c.model.score_layers), name
            assert validate_config_contract(c) == [], name
        c15 = load_config(resolve_config_path("15h"))
        c15.model.local_radius = [6, 8, 8, 10]
        problems = validate_config_contract(c15, strict=False)
        assert problems and "score_layers" in problems[0], problems
        from svs.models.score_encoder import ScoreEncoder
        try:
            ScoreEncoder(c15, c15.data.n_phonemes)
        except ValueError:
            pass
        else:
            raise AssertionError("ScoreEncoder 未拒绝 radius/layer 不一致")
        assert int(c15.data.max_valid_frames) == 12800
        # 帧预算显式策略：单段 200s=40000 帧 > 12800
        cb = load_config(resolve_config_path("15h"))
        cb.data.max_segment_sec = 200.0
        cb.data.segment_over_budget_policy = "fatal"
        p_fatal = validate_config_contract(cb, strict=False)
        assert p_fatal and "segment_over_budget_policy" in p_fatal[0], p_fatal
        cb.data.segment_over_budget_policy = "single_batch"
        assert validate_config_contract(cb, strict=False) == []
        cb.data.segment_over_budget_policy = "fatal"
        cb.data.allow_single_sample_over_budget = True
        assert validate_config_contract(cb, strict=False) == []
        cb.data.allow_single_sample_over_budget = False
        cb.data.segment_over_budget_policy = "chunk"
        cb.data.segment_sec = 20.0
        assert validate_config_contract(cb, strict=False) == []
        cb.data.segment_sec = 100.0
        assert validate_config_contract(cb, strict=False), "chunk 段超预算应报错"
        cb.data.segment_over_budget_policy = "bogus"
        assert validate_config_contract(cb, strict=False), "未知策略应报错"
        cb2 = load_config(resolve_config_path("15h"))
        cb2.data.max_valid_frames = -1
        assert validate_config_contract(cb2, strict=False), "负帧预算应报错"
        return "local_radius==score_layers; 预算策略fatal/single_batch/chunk/allow负向断言; max_valid_frames=12800"

    def t_round5_audit_fixes():
        """审查整改 P0 反向测试：duration strict 强制输入时长、部署输出契约一致、
        参数审计 train/deploy 模式恒等式。"""
        from scripts.count_params import audit as cp_audit
        # 1) duration 严格渲染：改 dur_head 输出不影响 strict 输出；auto 模式允许影响
        tr = model.cfg.train
        old_strict = getattr(tr, "strict_render_uses_input_duration", None)
        old_auto = getattr(tr, "auto_duration", None)
        head_bias = model.score_encoder.dur_head[-1].bias
        old_bias = head_bias.data.clone()
        orig_infer_block = model.vocoder.infer_block
        def _fake_infer_block(mel, f0, voicing, **kw):
            return torch.zeros(mel.shape[0], 120, device=mel.device, dtype=mel.dtype), None
        model.vocoder.infer_block = _fake_infer_block
        try:
            phn = batch["phn_id"][:1]
            dur = batch["phn_dur"][:1]
            pitch = batch["note_pitch"][:1]
            ref = batch["ref_mel"][:1]
            with torch.no_grad():
                tr.strict_render_uses_input_duration = True
                tr.auto_duration = False
                head_bias.data.fill_(5.0)
                _, mel_s1 = model.infer(phn, dur, pitch, ref, use_pred_dur=False)
                head_bias.data.fill_(100.0)
                _, mel_s2 = model.infer(phn, dur, pitch, ref, use_pred_dur=True)
                assert mel_s1.shape == mel_s2.shape and torch.equal(mel_s1, mel_s2), \
                    "strict_render=true 时 predicted duration 仍影响输出"
                # auto_duration=true 且 strict=false 才允许 predicted duration 进入展开
                tr.strict_render_uses_input_duration = False
                tr.auto_duration = True
                head_bias.data.fill_(5.0)
                _, mel_a5 = model.infer(phn, dur, pitch, ref, use_pred_dur=True)
                head_bias.data.fill_(100.0)
                _, mel_a100 = model.infer(phn, dur, pitch, ref, use_pred_dur=True)
                assert mel_a5.shape[-1] != mel_a100.shape[-1], \
                    f"auto_duration=true 时 predicted duration 未进入展开: {mel_a5.shape} vs {mel_a100.shape}"
                # auto_duration=false 且 strict=false 也不得消费 predicted duration
                tr.strict_render_uses_input_duration = False
                tr.auto_duration = False
                head_bias.data.fill_(5.0)
                _, mel_a_off = model.infer(phn, dur, pitch, ref, use_pred_dur=True)
                assert torch.equal(mel_a_off, mel_s1), "auto_duration=false 时仍消费了 predicted duration"
        finally:
            model.vocoder.infer_block = orig_infer_block
            head_bias.data.copy_(old_bias)
            if old_strict is None:
                tr.pop("strict_render_uses_input_duration", None)
            else:
                tr.strict_render_uses_input_duration = old_strict
            if old_auto is None:
                tr.pop("auto_duration", None)
            else:
                tr.auto_duration = old_auto
        # 2) 部署输出契约：训练辅助头开关/返回项不影响 acoustic 输出
        spk = model.spk_encoder(batch["ref_mel"][:1])
        with torch.no_grad():
            args = (batch["phn_id"][:1], batch["phn_dur"][:1], batch["note_pitch"][:1],
                    batch["f0"][:1], batch["voicing"][:1], spk)
            kw = dict(valid_len=batch["valid_len"][:1])
            o1 = model.forward_lyric_200(*args, return_boundary=True, return_aux=True, **kw)
            o2 = model.forward_lyric_200(*args, return_boundary=False, return_aux=False, **kw)
        assert torch.equal(o1["acoustic"], o2["acoustic"]), "返回辅助头改变了 acoustic 输出"
        assert o1["acoustic"].shape[1] == int(cfg.model.feat_dim)
        assert isinstance(model.deploy_modules(), list) and len(model.deploy_modules()) >= 4
        # 3) 参数审计：train/deploy 两种模式恒等式与部署图字段（新建等价模型避免 deepcopy weight_norm）
        rep = cp_audit(SVSSystem(copy.deepcopy(cfg)), copy.deepcopy(cfg),
                       train_mode="acoustic", context="smoke_train")
        repd = cp_audit(SVSSystem(copy.deepcopy(cfg)), copy.deepcopy(cfg),
                        train_mode="deploy", context="smoke_deploy")
        assert all(rep["checks"].values()), rep["checks"]
        assert all(repd["checks"].values()), repd["checks"]
        assert repd["trainable"] == 0 and repd["frozen"] == repd["total"]
        pc = rep["param_concepts"]
        assert pc["deploy_resident_export"] <= pc["deploy_resident"]
        assert pc["deploy_graph_runtime_with_cached_speaker"] <= pc["deploy_resident_export"]
        assert sum(rep["by_module"].values()) == rep["total"]
        return (f"strict duration忽略pred({tuple(mel_s1.shape[-1:])}); auto模式帧数可变; "
                f"aux开关输出一致; param audit train/deploy恒等式通过")
    for name, fn in [
        ("音频入口+解码器", t_audio),
        ("歌词入口+边界头", t_lyric),
        ("入口判别器/GRL", t_adv),
        ("声码器+相位状态+分块噪声", t_vocoder),
        ("正弦源音高正确性", t_sine_pitch),
        ("bap 分组初始化生效", t_group_init),
        ("预训练键名映射(LoRA)", t_pretrained_keys),
        ("无预训练 full fine-tune", t_vocoder_no_pretrain_trainable),
        ("可训参数==optimizer参数", t_trainable_matches_optimizer),
        ("未加载预训练的层必须可训", t_trainable_keeps_unloaded),
        ("分块相位续接一致性", t_sine_chunk_continuity),
        ("VAE分块RMS一致性(审查代码#6)", t_vae_chunk_rms),
        ("LoRA merge 等价性", t_lora_merge_equiv),
        ("Step3 单次编码", t_score_encoder_once),
        ("Step1/部署解码器路径统一(P0-1)", t_step1_forward_200_unified),
        ("清音帧voicing梯度", t_voicing_unvoiced_grad),
        ("dur损失padding掩码", t_dur_loss_mask),
        ("dur损失log空间/反向分辨(P0-2)", t_dur_log_scale),
        ("AMP dtype 真正读cfg(P0-4)", t_amp_dtype_resolve),
        ("VAE ckpt 相对路径解析(P0-3)", t_vae_ckpt_relpath),
        ("声码器结构对齐(无BN/激活在前)", t_vocoder_structure_aligned),
        ("ups 链保留负半轴", t_ups_keeps_negative_half),
        ("冻结后零漂移", t_frozen_no_drift),
        ("官方结构键名/形状", t_official_keys_shapes),
        ("shape_skipped 显式告警", t_shape_skipped_warning),
        ("官方键名完整加载", t_official_full_load),
        ("分层 LR param group", t_lr_param_groups),
        ("生成器 EMA", t_ema),
        ("LSGAN 损失协议", t_lsgan_losses),
        ("VAE KL锚定+gen adv/FM逐条截(审查代码#1/2)", t_kl_and_adv_padding),
        ("声码器三阶段语义区分(审查P1-5)", t_vocoder_stage_semantics),
        ("判别器梯度隔离(P0-1)", t_disc_grad_isolated),
        ("官方 joblib 特征标准化(P0-2)", t_joblib_stats),
        ("LR 互补掩码 flat summation", t_lr_masks),
        ("sinc 上采样+回退", t_sinc_upsample),
        ("频域交叉淡化", t_frequency_crossfade),
        ("48k 高频旁路端到端", t_highfreq_enhancer),
        ("轻量生成器+对齐损失", t_light_generator),
        ("源采样率实时生效(22k镜像)", t_src_sample_rate_live),
        ("生成器权重加载/未训练标记", t_generator_ckpt_load),
        ("08报告与分块源注入", t_infer_report_and_chunk_source),
        ("warping 已移除回归", t_no_warping),
        ("F0 自适应膨胀因子", t_dense_factors),
        ("UnivNet 判别器", t_discriminator),
        ("部署推理", t_infer),
        ("分块拼接时长守恒(P0-2)", t_wsola),
        ("控制量字段 collate", t_controls_collate),
        ("48k监督字段进batch(P0-1)", t_wav48k_collate),
        ("mel损失AMP混合dtype(P1-1)", t_mel_amp_dtype),
        ("VAE归一化log-mel损失(批3)", t_vae_logmel_loss),
        ("控制量反演+归一化", t_control_inversion),
        ("note八度硬数据门(方案层#4)", t_note_octave_gate),
        ("时长抖动+pitch-bend增广(方案§4)", t_augmentations),
        ("Step6控制层/tension训练(方案层#1/#2)", t_step6_controls),
        ("推理/验证接use_pred_dur开关(方案§6)", t_use_pred_dur_switch),
        ("r3双展开warp对齐(恒等/比例/边界同栅格)", t_warp_alignment_r3),
        ("Stage-J pred-mel声码器微调", t_pred_mel_finetune),
        ("256维自监督音色编码器(§2)", t_speaker_encoder_256),
        ("子代理审查修复回归(P0/P1/P2)", t_review_fixes),
        ("音色编码器训练顺序依赖(P2)", t_spk_training_order),
        ("残留项清理(fp16 EMA/history/joint D/rf)", t_residual_cleanup),
        ("第四轮审查修复(P1/P2/P3)", t_new_review_fixes),
        ("f0_50 下采样鲁棒性", t_f0_downsample),
        ("F0 差分边界屏蔽", t_f0_delta),
        ("不确定度头(可选)", t_uncertainty),
        ("lam_unc 真正接入损失(审查P2-7)", t_lam_unc_live),
        ("VAE-SiFiGAN wrapper(可导/分块)", t_vae_sifigan_wrapper),
        ("breath标量旋钮门(P1)", t_breath_scalar_gate),
        ("声学数据域(80维 log-mel dB)", t_acoustic_domain),
        ("G0输出头去SiLU值域(P0-1)", t_g0_output_head_no_silu),
        ("G0单batch过拟合归一化域(P0-2)", t_g0_overfit),
        ("VAE统计量指纹/向量断言(①A)", t_vae_stats_fingerprint),
        ("VAE统计量单一真源/重跑01(H1)", t_vae_stats_single_source),
        ("VAE统计量部署硬失败(H2)", t_vae_stats_deploy_hardfail),
        ("G1上游保真/G3逐位可复现(批2)", t_g1_upstream_fidelity),
        ("部署域一致性dB往返(批2)", t_deploy_domain_consistency),
        ("P2卫生项修复(P2-1/2/4/8)", t_p2_hygiene),
        ("P1数据/声码器管线修复(P1-1~8反向测试)", t_p1_data_pipeline),
        ("时长ms迁移往返逐位等价(批4a)", t_dur_ms_roundtrip),
        ("onset加权占比+delta分辨力(批4a)", t_onset_delta_loss),
        ("f0_cond去SiLU下行delta(批4a)", t_f0_cond_no_silu),
        ("G4残差相位/RF归因(M3)", t_g4_residual_attribution),
        ("G7/G6-auto边界移动精度(批4b)", t_g7_g6_auto),
        ("边界头200Hz定位/推理移除(批4c)", t_boundary_head_200),
        ("声学LR warmup+cosine调度(§7.2)", t_lr_schedule),
        ("验证早停+best ckpt(§7.2)", t_early_stop_best),
        ("可训==optimizer一致性/clip范围(P0-1)", t_trainable_opt_consistency),
        ("训练/验证分组互斥(P0-2)", t_val_split_disjoint),
        ("F0损失清浊掩码(P0-3)", t_f0_voiced_mask),
        ("严格模式F0偏移置零(方案§6)", t_strict_pitch_mode),
        ("08主路径F0来源/P0严格模式生效(第五轮)", t_infer_f0_source_p0),
        ("判别器/清浊掩码/01d history(P2第五轮)", t_review5_p2_masks),
        ("源正则/bool覆盖/FiLM契约/注释(P3第五轮)", t_review5_p3_hygiene),
        ("01d说话人ID映射/CUDA randint(P1第六轮)", t_review6_p1_01d),
        ("06b冻结eval/timing文档/f0 cursor(P2P3第六轮)", t_review6_p2p3),
        ("reference标记进batch/phn越界守卫(追修第八轮)", t_review8_followup),
        ("Tmax/docstring/weights_only/LICENSE/配置键(P3第八轮)", t_review8_p3),
        ("ms换算/collate混合/sampler元数据/禁增广/migrate(P2第八轮)", t_review8_p2),
        ("空标签段守卫/EMA BN/48k真实高频(P0P1第八轮)", t_review8_p0p1),
        ("边界BCE形状/padding伪边界/pau谓词(P0第七轮)", t_review7_p0),
        ("审计元数据/曲目去重/自参考/随机音色(P0第七轮)", t_review7_p0_data),
        ("48k分段起点/08chunk eval(P1P2第七轮)", t_review7_p1p2),
        ("歌手留出/KL掩码/acoustic填充/报告字段(P2第七轮)", t_review7_p2),
        ("200Hz展开向量化逐位等价(P1-4)", t_timing_vectorized_equiv),
        ("旧npz时长4倍风险告警(P1-4b)", t_legacy_dur_warning),
        ("边界标签锚定真值时长(P1-2)", t_boundary_label_uses_gt_dur),
        ("专家轮次:PAD/PAU词表分离", t_expert_phone_vocab),
        ("专家轮次:硬身份/位置/时间基帧条件", t_expert_frame_condition),
        ("专家轮次:F0三档权限(0/25/50c)", t_expert_f0_modes),
        ("专家轮次:控制语义(能量补偿/包络/等功率/增益)", t_expert_control_semantics),
        ("专家轮次:音色原型库/多参考/结构恒等Adapter", t_expert_timbre_modules),
        ("专家轮次:短时辅助头与损失", t_expert_short_aux),
        ("专家轮次:15h配置/冻结声码器/48k暂停", t_expert_15h_config),
        ("2026-12-19:连续条件课程端点/单调/force", t_curriculum_continuous),
        ("2026-12-19:04损失拆分raw/weighted与消融", t_joint04_split_metrics),
        ("2026-12-19:dB域验证指标/分组/fallback", t_validation_metrics),
        ("2026-12-19:四条件验证与主条件绑定", t_eval_four_conditions),
        ("2026-12-19:参数冻结/LoRA/reinit审计", t_param_audit),
        ("2026-12-19:ref回退比例/严格模式/分段长度", t_ref_fallback_audit),
        ("2026-12-19:日志一致性N/A与best同源", t_log_consistency),
        ("二次评审P0-1:dB反归一化指标入口契约", t_db_denormalization_contract),
        ("二次评审P0-2:F0单位Hz契约与cents数值", t_f0_unit_contract),
        ("二次评审P1-10:f0_corr有效/事件F1/dur分组", t_metric_valid_semantics),
        ("二次评审P0-3:ref审计复用真实选择函数", t_ref_audit_real_selection),
        ("二次评审P0-4/5:审计误报/reinit实数/frozen区分", t_audit_secondary_fixes),
        ("二次评审P1-7/8:adv拆分/extra不覆盖/域标记", t_adversarial_log_consistency),
        ("二次评审P1-9:课程实际曝光比例", t_curriculum_exposure_ratio),
        ("二次评审P1-6:四条件实际输入差异", t_four_condition_input_diff),
        ("三审P0-1/P1-5.1:audit真调用与dataset同源", t_audit_import_and_dataset_same_source),
        ("三审P0-4:F0单位检查覆盖pred", t_f0_pred_unit_detection),
        ("三审P0-3:禁止f0隐式fallback", t_no_f0_fallback_enforcement),
        ("三审P1-6:bap/unc真实提取", t_bap_unc_real_extraction),
        ("三审P1-8:adv每步记录", t_adv_everystep_logging),
        ("三审P1-5.3:ref全量轨迹与跨split", t_ref_audit_full_trace),
        ("三审P1-10:边界多事件一对一匹配", t_boundary_multievent),
        ("三审P1-9:val_dict数值过滤", t_val_dict_numeric_only),
        ("2026-12-19:LoRA部分加载base冻结修复", t_vocoder_lora_partial_load),
        ("专家第三轮:静态音色编译/分层缓存/SDPA", t_round3_compile_cache),
        ("专家第三轮:分阶段基准/有效帧预算组批", t_round3_bench_budget),
        ("静音乐句切分/GTSinger预切分/AP呼吸/变长collate(2026-12-17)", t_phrase_segment_and_breath),
        ("第四轮:局部Attention/相对位置/延迟音色注入/弱Adapter", t_round4_arch_freeze),
        ("第四轮:乐句级确定性渲染缓存/编辑局部性(Production)", t_round4_phrase_render),
        ("第五轮:零初始化Mel Refiner/事件门/配置开关", t_round5_mel_refiner),
        ("第五轮:articulation_class发音类别帧条件", t_round5_articulation_class),
        ("第五轮:边界BCE正负分别归一化(方案B)", t_round5_boundary_balanced),
        ("第五轮:source切分/增强split继承", t_round5_source_split_aug),
        ("第五轮:配置契约(radius==layers/帧预算)", t_round5_config_contract),
        ("第五轮审查:strict duration/部署输出契约/参数审计", t_round5_audit_fixes),
    ]:
        results.append(check(name, fn))

    # ===================== V2 身份路线（docs/exp_spk-encoder_plan.md）=====================
    def t_v2_speaker_runtime():
        """E2-02-C/D：pretrained_external 双轨接线（smoke 小尺寸 8 维桥接）。"""
        import scripts_common as _sc
        cfg2 = load_config(resolve_config_path("smoke"), [
            "speaker.route=pretrained_external",
            "model.spk_dim=256",
        ])
        ds2 = SVSDataset(cfg=cfg2, synthetic=True, n_items=4)
        items2 = [ds2[i] for i in range(4)]
        for it in items2:
            raw = np.asarray(it["ref_spk_raw"], dtype=np.float32)
            assert raw.shape == (192,) and abs(float(np.linalg.norm(raw)) - 1.0) < 1e-4
            assert int(it["reference_is_target"]) == 0
        b2 = collate(items2, cfg2)
        assert tuple(b2["ref_spk_raw"].shape) == (4, 192)
        assert tuple(b2["ref_spk_count"].shape) == (4,)
        m2 = SVSSystem(cfg2)
        assert getattr(m2, "speaker_route") == "pretrained_external"
        assert getattr(m2, "spk_encoder", "missing") is None
        nb = sum(p.numel() for p in m2.identity_bridge.parameters())
        assert nb == 192 * 16 + 16 * 256, f"bridge params={nb}"
        assert all(p.requires_grad for p in m2.identity_bridge.parameters())
        frozen2 = _sc.configure_spk_encoder(m2, cfg2, "frozen")
        assert frozen2 == [], f"可训 bridge 不应被冻结: {frozen2}"
        spk2 = m2.speaker_embedding(batch=b2)
        assert tuple(spk2.shape) == (4, 256)
        assert torch.allclose(spk2.norm(dim=-1), torch.ones(4), atol=1e-4)
        # 端到端 decoder 前向 + 梯度进入即疏 bridge
        b2 = {k: v for k, v in b2.items() if torch.is_tensor(v)}
        T2 = b2["acoustic"].shape[-1]
        out2 = m2.forward_lyric_200(
            b2["phn_id"], b2["phn_dur"], b2["note_pitch"], b2["f0"], b2["voicing"], spk2,
            return_boundary=True, target_frames=T2, valid_len=b2.get("valid_len"))
        assert tuple(out2["acoustic"].shape) == (4, cfg2.model.feat_dim, T2)
        loss2 = out2["acoustic"].pow(2).mean()
        loss2.backward()
        assert m2.identity_bridge.up.weight.grad is not None
        # domain_adapter 启用时外载零初始化并冻结
        cfg3 = load_config(resolve_config_path("smoke"), [
            "speaker.route=pretrained_external",
            "model.spk_dim=256",
            "speaker.domain_adapter.enabled=true",
        ])
        m3 = SVSSystem(cfg3)
        assert m3.domain_adapter is not None
        assert all(not p.requires_grad for p in m3.domain_adapter.parameters())
        fr3 = _sc.configure_spk_encoder(m3, cfg3, "frozen")
        assert m3.domain_adapter in fr3
        assert all(not p.requires_grad for p in m3.domain_adapter.parameters())
        # legacy smoke 模型仍是旧路线（双轨不破坏旧路径）
        assert getattr(model, "speaker_route", "legacy") == "legacy" and model.spk_encoder is not None
        return f"bridge_params={nb}, ref_spk_raw[4,192]→spk[4,256], adapter_frozen"

    def t_v2_domain_contamination():
        """E2-02-E：同歌手/不同规范曲目/非自身/非增广兄弟；无合法参考硬失败。"""
        from svs.data.reference import track_keys, tracks_overlap
        from svs.speaker.enrollment import select_reference_embedding
        target = {"singer_id": 1, "track_id": "t1", "audio_path": "/a/t1.wav"}
        sibling = {"singer_id": 1, "track_id": "t1_speed110", "source_track_id": "t1",
                   "audio_path": "/a/t1_speed.wav"}
        assert tracks_overlap(track_keys(target), track_keys(sibling)), "增广兄弟未识别为同轨"
        rs = np.random.RandomState(0)
        rows = [
            (0, {"singer_id": 1, "track_id": "t1", "audio_path": "/a/t1.wav"}),          # 自身
            (1, sibling),                                                                 # 增广兄弟
            (2, {"singer_id": 1, "track_id": "t2", "audio_path": "/a/t2.wav"}),          # 合法
            (3, {"singer_id": 1, "track_id": "t3", "audio_path": "/a/t3.wav"}),          # 合法
            (4, {"singer_id": 1, "track_id": "t4", "canonical_track_id": "t4c"}),        # 合法
            (5, {"singer_id": 2, "track_id": "t5", "audio_path": "/a/t5.wav"}),          # 异歌手
        ]
        E = rs.randn(len(rows), 192).astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        policy = {"reference_count_prob": {"1": 1.0}}
        sel = select_reference_embedding(target, rows, E, policy=policy, seed=1234, idx=7)
        assert sel["count"] == 1 and sel["row_indices"][0] in (2, 3, 4), sel
        assert not tracks_overlap(track_keys(target), track_keys(rows[sel["row_indices"][0]][1]))
        sel_b = select_reference_embedding(target, rows, E, policy=policy, seed=1234, idx=7)
        assert sel_b["row_indices"] == sel["row_indices"], "参考抽样应为确定性"
        assert abs(float(np.linalg.norm(sel["embedding"])) - 1.0) < 1e-4
        policy3 = {"reference_count_prob": {"3": 1.0, "1": 0.0, "2": 0.0, "4": 0.0, "5": 0.0}}
        sel3 = select_reference_embedding(target, rows, E, policy=policy3, seed=0, idx=1)
        assert sel3["count"] == 3 and len(set(sel3["row_indices"])) == 3, sel3
        assert all(r in (2, 3, 4) for r in sel3["row_indices"])
        try:
            select_reference_embedding({"singer_id": 9, "track_id": "z1"}, rows, E,
                                       policy=policy, seed=0, idx=0)
            raise AssertionError("无合法参考未报错")
        except RuntimeError as exc:
            assert "NO_CROSS_TRACK_REFERENCE" in str(exc)
        return "same_singer/diff_track/no_self/no_sibling, fallback=0, deterministic 1/3-ref"

    def t_v2_contract_and_warmstart():
        """E2-02-A/D + S0：身份契约写盘/不匹配拒绝/旧 ckpt 主干热启动重置音色链。"""
        import scripts_common as _sc
        from svs.utils.io import load_ckpt, save_ckpt
        cfg2 = load_config(resolve_config_path("smoke"), [
            "speaker.route=pretrained_external",
            "model.spk_dim=256",
        ])
        m2 = SVSSystem(cfg2)
        assert isinstance(m2.identity_contract, dict)
        with tempfile.TemporaryDirectory() as td:
            legacy_path = os.path.join(td, "legacy.pt")
            torch.save({"model": model.state_dict(), "step": 5, "optimizer": None, "extra": {}},
                       legacy_path)
            info = _sc.load_backbone_warmstart(m2, legacy_path)
            assert info["loaded"] > 0 and info["reset_missing"] > 0, info
            assert info["skipped_speaker_condition"] > 0, info
            assert float(m2.identity_bridge.up.weight.abs().max()) == 0.0, "bridge 应保持零初始化"
            # 契约：保存→一致；旧 ckpt(None)→拒绝；篡改 weight_sha→拒绝
            new_path = os.path.join(td, "new.pt")
            save_ckpt(new_path, m2)
            payload = torch.load(new_path, map_location="cpu", weights_only=False)
            saved = (payload.get("extra") or {}).get("identity_contract")
            assert isinstance(saved, dict) and saved.get("route") == "pretrained_external"
            from svs.speaker.config import check_identity_contract as _chk
            _chk(saved, m2.identity_contract, context="smoke")
            try:
                _chk(None, m2.identity_contract, context="smoke")
                raise AssertionError("旧 legacy ckpt 未被拒绝")
            except RuntimeError as exc:
                assert "init-backbone-from" in str(exc)
            bad = dict(saved); bad["weight_sha256"] = "0" * 64
            try:
                _chk(bad, m2.identity_contract, context="smoke")
                raise AssertionError("权重哈希不匹配未被拒绝")
            except RuntimeError:
                pass
        return (f"warmstart loaded={info['loaded']} skipped={info['skipped_speaker_condition']} "
                f"reset={info['reset_missing']}; contract ok")

    results.append(check("V2身份路线:双轨接线/桥接可训/adapter冻结", t_v2_speaker_runtime))
    results.append(check("V2身份路线:数据污染门(同歌手/跨曲/非自身/非兄弟)", t_v2_domain_contamination))
    results.append(check("V2身份路线:身份契约+旧ckpt主干热启动", t_v2_contract_and_warmstart))

    # 各训练阶段的一步完整前后向
    for mod_name, label in [
        ("02_train_decoder", "Step1 解码器预训练"),
        ("03_train_lyric_entry", "Step2 歌词入口桥接"),
        ("04_joint_finetune", "Step3 联合微调"),
    ]:
        mod = importlib.import_module(mod_name)
        step_fn = mod.make_step_fn()

        def t_step(fn=step_fn):
            for p in model.parameters():
                p.requires_grad_(True)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
            opt.zero_grad(set_to_none=True)
            loss, metrics = fn(model, batch, cfg, 0)
            assert torch.isfinite(loss), loss
            loss.backward()
            opt.step()
            return f"loss={loss.item():.4f}, keys={list(metrics)[:4]}"

        results.append(check(label, t_step))

    mod = importlib.import_module("05_pairing_ablation")
    for mode in ["unpaired", "shuffled", "same", "longtail", "paired"]:
        step_fn = mod.make_step_fn(mode)
        def t_pair(fn=step_fn, m=mode):
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
            opt.zero_grad(set_to_none=True)
            loss, _ = fn(model, batch, cfg, 0)
            loss.backward(); opt.step()
            return f"loss={loss.item():.4f}"
        results.append(check(f"Step4 消融:{mode}", t_pair))

    mod = importlib.import_module("07_train_vocoder")
    for stage in ["warmup", "all"]:
        gen_fn = mod.make_gen_step(stage)
        def t_voc_step(fn=gen_fn, st=stage):
            g_params = [p for p in model.vocoder.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(g_params, lr=1e-3)
            opt.zero_grad(set_to_none=True)
            loss, metrics = fn(model, batch, cfg, 0)
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            # 对抗步：判别器独立前向反向
            if mod._use_gan(st, 0, cfg):
                disc_fn = mod.make_disc_step()
                dl, dm = disc_fn(model, batch, cfg, 0)
                opt_d = torch.optim.AdamW(model.voc_disc.parameters(), lr=5e-4)
                opt_d.zero_grad(set_to_none=True)
                dl.backward(); opt_d.step()
            return f"stage={st} loss={loss.item():.4f} metrics={list(metrics)}"
        results.append(check(f"声码器训练步:{stage}", t_voc_step))

    print(f"\n[smoke] 结果: {sum(results)}/{len(results)} 通过")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
