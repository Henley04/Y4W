#!/usr/bin/env python3
"""§2 自监督说话人/音色编码器训练（zero-shot 优先）。

替换旧的统计池化 ReferenceEncoder。训练目标（伪歌手标签 = manifest 的 singer_id，
无标数据可换聚类伪标签，接口一致）：
- AAM-softmax(ArcFace)：伪 ID 角度间隔分类；
- SupCon：同歌手跨曲为正（防学到歌曲/旋律身份），跨歌手为负；
- EMA 自蒸馏：同一参考 mel 的两个增广视角 embedding 余弦一致（防坍缩、学音色）。
歌声增广（编码音色而非内容/音高）：mel 频率轴微扰（formant/EQ 近似）、时域随机裁剪、
能量扰动、高斯噪声。编码器训练期解冻，导出后由 SVSSystem 冻结部署。

用法：
  python scripts/01d_train_speaker.py --manifest outputs/features/manifest.jsonl --stats outputs/features/stats.json
  python scripts/01d_train_speaker.py --synthetic --n-items 64 --steps 50   # smoke
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

from scripts_common import add_common_args, default_out
from svs.config import load_config, resolve_config_path
from svs.data.dataset import SVSDataset
from svs.models.speaker_encoder import (SelfSupervisedSpeakerEncoder,
                                        aam_softmax_loss, supcon_loss)


# ref_mel 域：wav_to_mel 为 log(clamp(mel, 1e-5))，log 域下限 ≈ -11.5。
# 审查 P1-2：旧增广把 ref_mel 当线性幅度域（EQ 用乘法、padding 填 0），
# 但 log 域里 0 = 满量程（线性幅度 1），乘法 EQ = 线性域幂运算而非逐带增益。
# 修复：EQ/能量微扰改 log 域**加法**（加常数 = 线性域乘增益），padding 填
# 逐带静音值（log 下限）而非满量程 0，否则最多 25% 帧是满量程伪影。
_LOG_MEL_SILENCE = float(np.log(1e-5))   # ≈ -11.5129，与 wav_to_mel 的 clamp 下限一致


def _pad_silence(v, pad_right):
    """在时域尾部补 log 域静音值（非 0=满量程）。v: [B,D,T]。"""
    if pad_right <= 0:
        return v
    silence = v.new_full((v.shape[0], v.shape[1], pad_right), _LOG_MEL_SILENCE)
    return torch.cat([v, silence], dim=-1)


def augment_ref(mel, step):
    """参考 mel 增广：log 域频率轴微扰 + 能量扰动 + 噪声 + 时域裁剪。返回两个视角。

    ref_mel 是 log(clamp(mel,1e-5))（≈[-11.5,+2]），所有增益都在 log 域用加法施加：
    log 域加常数 c = 线性域乘 e^c，这才是 EQ/能量的逐带/全局增益；padding 用
    log 下限（静音），绝不填 0（满量程）。
    """
    B, D, T = mel.shape
    g = torch.Generator(device=mel.device).manual_seed(step * 977 + 13)
    v1 = mel.clone()
    # 频率轴 EQ 微扰（log 域逐频带加性偏置，= 线性域逐带增益）
    eq_db = 0.15 * torch.randn(B, D, 1, generator=g, device=mel.device, dtype=mel.dtype)
    v1 = v1 + eq_db
    # 能量扰动（log 域加常数）+ 噪声
    v1 = v1 + 0.1 * torch.randn(B, 1, 1, generator=g, device=mel.device, dtype=mel.dtype)
    v1 = v1 + 0.02 * torch.randn_like(v1)
    # 视角2：不同 EQ + 随机时移裁剪（整句池化16帧，裁剪到14帧再补齐静音）
    v2 = mel.clone() + 0.15 * torch.randn(B, D, 1, generator=g, device=mel.device, dtype=mel.dtype)
    if T > 8:
        # 审查 P1（第六轮）：g 是 mel.device 上的 generator，旧调用漏 device →
        # CUDA 上 generator(device=cuda) 与默认 CPU randint 不匹配，第一步即崩。
        shift = int(torch.randint(0, max(1, T // 4), (1,), generator=g,
                                  device=mel.device).item())
        v2 = v2[..., shift:]
        v2 = _pad_silence(v2, shift)
    return v1, v2


def _item_spk_id(item):
    """manifest 与 npz 的说话人字段名不一致：manifest 写 singer_id、npz 写 spk_id。

    子代理审查追修：resolve_speaker_ids 读 manifest 的 spk_id 全取默认 0 →
    真实数据直接 SystemExit。两处都认，优先 spk_id（npz/合成），回退 singer_id。
    """
    v = item.get("spk_id", None)
    if v is None:
        v = item.get("singer_id", 0)
    return int(np.asarray(v).reshape(-1)[0])


def resolve_speaker_ids(ds, cap):
    """把（可能任意非连续的）真实 spk_id 映射为连续 AAM 类索引 [0,K-1]。

    审查 P1（第六轮）：旧实现用 ``max(spk_id)+1`` 推断 n_spk 再按 n_spk 取模，
    真实数据 singer_id 若为 [20,40,60]，n_spk 被 cap 到 20、三者全取模为 0 →
    AAM 有效类数静默退化为 1，音色编码器坍缩。这里改为全量收集 + 显式映射：
    K<2 直接报错（无监督对比至少需要两类），K>cap 报错（禁止静默截断/取模）。
    """
    if hasattr(ds, "items"):
        raw = sorted({_item_spk_id(ds.items[i]) for i in range(len(ds))})
    else:
        raw = sorted({_item_spk_id(ds[i]) for i in range(len(ds))})
    if len(raw) < 2:
        raise SystemExit("[01d][error] 只有 1 个歌手 ID：AAM+SupCon 至少需要 2 类，"
                         "否则音色编码器会静默坍缩；请检查 manifest 的 singer_id/spk_id 字段")
    if len(raw) > cap:
        raise SystemExit(f"[01d][error] 歌手数 {len(raw)} > cfg.data.num_speakers={cap}；"
                         "请增大 num_speakers（禁止静默截断或取模）")
    return {v: i for i, v in enumerate(raw)}, len(raw)


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__), __doc__)
    p.add_argument("--epochs", type=int, default=1, help="训练轮数（每轮遍历 loader）")
    args = p.parse_args()
    cfg = load_config(resolve_config_path(args.config), args.overrides)
    if args.steps is not None:
        cfg.train.max_steps = args.steps
    ds = SVSDataset(manifest=args.manifest, cfg=cfg, synthetic=args.synthetic,
                    n_items=args.n_items)
    if len(ds) == 0:
        raise SystemExit("[01d] 空数据集")
    # 伪歌手 ID 集合：真实 singer_id 可为任意非连续整数，必须显式映射为连续类索引
    # （旧 max+1 / %n_spk 会让 [20,40,60] 全落 0 → 静默坍缩，见 resolve_speaker_ids）
    id2idx, n_spk = resolve_speaker_ids(ds, int(cfg.data.num_speakers))
    device = torch.device(args.device)
    enc = SelfSupervisedSpeakerEncoder(cfg, cfg.audio.n_mels).to(device)
    ema = copy.deepcopy(enc).to(device)
    for q in ema.parameters():
        q.requires_grad_(False)
    ema.eval()
    # AAM 分类头权重：必须入 optimizer，否则分类方向固定随机、AAM 项学不到东西
    # （子代理审查 P2）。与编码器同 opt 一起更新。
    weight = torch.nn.Parameter(torch.randn(n_spk, cfg.model.spk_dim, device=device) * 0.01)
    opt = AdamW(list(enc.parameters()) + [weight], lr=cfg.train.lr)
    out = default_out(args, "speaker_encoder")
    os.makedirs(out, exist_ok=True)

    lam_aam = float(getattr(cfg.train, "spk_lam_aam", 1.0))
    lam_con = float(getattr(cfg.train, "spk_lam_supcon", 0.5))
    lam_ema = float(getattr(cfg.train, "spk_lam_ema", 0.5))
    decay = float(getattr(cfg.train, "spk_ema_decay", 0.999))

    enc.train()
    step = 0
    # 审查 P2（第五轮）：与 07/Trainer 对齐，max_steps 可达 100k，history 必须有界
    history = deque(maxlen=2000)
    max_steps = int(cfg.train.max_steps)
    import random
    order = list(range(len(ds)))
    while step < max_steps:
        if step % len(order) == 0:
            random.Random(cfg.train.seed + step).shuffle(order)
        idx = order[step % len(order)]
        item = ds[idx]
        mel = torch.as_tensor(item["ref_mel"], dtype=torch.float32, device=device).unsqueeze(0)
        # ref_mel 是 [n_mels, Tref]（01 池化到 16 帧），Tref 与 n_mels 无关。
        # 审查（子代理 P0）：旧守卫 `mel.shape[-1] < cfg.audio.n_mels`（16<80 恒真）
        # 会 continue 跳过 step+=1 → 死循环。改为按帧数补零到最小长度，不跳过。
        min_t = 8
        if mel.shape[-1] < min_t:
            # 审查 P1-2：log 域补 0=满量程，须补静音值（log 下限）
            mel = _pad_silence(mel, min_t - mel.shape[-1])
        sid = torch.tensor([id2idx[_item_spk_id(item)]], device=device)
        v1, v2 = augment_ref(mel, step)
        e1 = enc(v1)
        e2 = enc(v2)
        loss_aam = aam_softmax_loss(e1, sid, weight)
        # SupCon 需要批内多样本；单样本退化为 0，用 AAM+EMA 主导向
        loss_con = supcon_loss(torch.cat([e1, e2]), torch.cat([sid, sid]))
        with torch.no_grad():
            t2 = ema(v2)
        loss_ema = 1.0 - F.cosine_similarity(e1, t2).mean()
        loss = lam_aam * loss_aam + lam_con * loss_con + lam_ema * loss_ema
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            # 第八轮 F3（P1）：EMA 教师必须同步 BatchNorm 的 running_mean/var
            # buffer——它们不是 parameters()，旧实现只 EMA 权重，BN buffer 永远停在
            # 初始值（实测 enc mean 0.0046 vs ema 0.0），教师用未归一化特征，
            # spk_lam_ema 自蒸馏失准、保存的 ema_state_dict 统计量也是初始。
            for pe, pt in zip(enc.parameters(), ema.parameters()):
                pt.mul_(decay).add_(pe.detach(), alpha=1.0 - decay)
            enc_bd = dict(enc.named_buffers())
            for name, pb in ema.named_buffers():
                if name in enc_bd:
                    pe_b = enc_bd[name]
                    if pb.is_floating_point() and pb.shape == pe_b.shape:
                        pb.mul_(decay).add_(pe_b.detach(), alpha=1.0 - decay)
                    else:
                        pb.copy_(pe_b)
        history.append({"step": step, "loss": float(loss.detach()),
                        "aam": float(loss_aam.detach()), "ema": float(loss_ema.detach())})
        if step % max(1, cfg.train.log_every) == 0:
            print(f"[01d] step={step} loss={loss.item():.4f} aam={loss_aam.item():.4f} "
                  f"ema={loss_ema.item():.4f}")
        step += 1

    torch.save({"state_dict": enc.state_dict(), "spk_dim": cfg.model.spk_dim,
                "n_spk": n_spk, "ema_state_dict": ema.state_dict(),
                "aam_weight": weight.detach().cpu()},
               os.path.join(out, "speaker_encoder.pt"))
    with open(os.path.join(out, "train_stats.json"), "w", encoding="utf-8") as fh:
        json.dump({"steps": step, "spk_dim": cfg.model.spk_dim, "n_spk": n_spk,
                   "history": list(history)}, fh, indent=2)
    print(f"[01d] 完成；{cfg.model.spk_dim}维自监督音色编码器 -> {out}")


if __name__ == "__main__":
    main()
