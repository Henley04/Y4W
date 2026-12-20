#!/usr/bin/env python3
"""声码器微调：VAE-SiFiGAN（或官方 SiFi-GAN）生成器 + 当前 UnivNet MPD/MRD 判别器。

生成器输入为 80维 log-mel(dB)；两种 arch 均提供 forward_with_source / 分层 param group / EMA 所需 cfg。

微调协议（FINAL_PLAN 3.1 / R4）：
- 损失 = mel-spectral(45) + 源正则(1) + LSGAN/MSE 对抗(1) + feature matching(2)；**去掉 wav L1**。
- 优化器 G/D 均 Adam(betas=(0.5,0.9), wd=0)，grad_norm=10，CosineAnnealingLR，
  生成器 EMA(decay 0.999)；源网 sn.*/encoder.* 极低 LR、滤波网 fn.*/decoder.* 较高 LR（param group）。
- device/AMP/grad_accum 真实生效（此前 --device cuda 被静默忽略）。

--stage 四阶段语义：
  - warmup：纯生成器（mel+源正则），无对抗、判别器不更新；
  - disc：生成器 + 判别器交替对抗（标准 LSGAN + feature matching）；
  - joint：**冻结判别器作固定 critic，只训生成器**（生成器在已训判别器下精修，
    与 disc 真正区分，此前 disc/joint 行为完全相同）；
  - all：warmup 步数后自动进入交替对抗。
生成器与判别器始终独立前向 + 反向。
--pretrained 显式加载预训练权重（官方 SiFi-GAN / VAE-SiFiGAN；vae_sifigan 构造时已加载自带
checkpoint，传此参数会重载；第一层按配置重初始化），高层 fn conv 只训 LoRA。
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import time

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from scripts_common import add_common_args, build, default_out, set_requires_grad
from svs.train.trainer import eval_frozen_modules
from svs.utils.audio import mel_spectral_loss, vae_logmel_loss, source_regularization


def _use_gan(stage, step, cfg):
    """生成器是否施加对抗损失。warmup 关闭；disc/all/joint 开启。"""
    if stage == "warmup":
        return False
    if stage in ("disc", "joint"):
        return True
    # all：warmup 步数之后才上对抗；warmup 上限为总步数的一半，
    # 避免短跑（smoke/小数据）时 warmup 吃掉全部步数导致对抗永不启用。
    total = max(1, cfg.train.max_steps)
    warm = int(getattr(cfg.train, "voc_warmup_steps", total // 2))
    warm = min(warm, total // 2)
    return step >= warm


def _train_disc(stage):
    """判别器是否本阶段更新（三阶段语义区分，见 07 顶部 docstring）。

    - warmup：无对抗，判别器不更新；
    - disc：生成器 + 判别器交替（标准对抗）；
    - joint：**冻结判别器做固定 critic，只训生成器**——生成器在已训练判别器
      下继续精修，避免判别器与生成器同时漂移导致对抗失衡。
    - all：与 disc 相同（交替），仅 warmup 由步数控制。
    """
    return stage not in ("warmup", "joint")


def _lsgan_fake(scores):
    """生成器侧 LSGAN：让判别器把假样本判为真（MSE to 1）。"""
    if not scores:
        return 0.0
    return sum(F.mse_loss(s, torch.ones_like(s)) for s in scores) / len(scores)


def _lsgan_disc(d_real, d_fake):
    """判别器侧 LSGAN：真样本 -> 1，假样本 -> 0。"""
    if not d_real:
        return 0.0
    real = sum(F.mse_loss(s, torch.ones_like(s)) for s in d_real) / len(d_real)
    fake = sum(F.mse_loss(s, torch.zeros_like(s)) for s in d_fake) / len(d_fake)
    return real + fake


def _valid_slices(batch, wav, cfg, guard_frames=0):
    """审查 P1-8：按每条 `valid_len` 给出切片，不再用 batch 内 max 让 padding 泄漏。

    旧实现 `n_valid = valid_len.max()*hop` 对混合长度批次会把短句的零 padding 当真实
    监督喂进 mel / 对抗损失。返回 [(sample_idx, n_samples_i), ...] 逐条截断。
    """
    hop = int(getattr(cfg.audio, "hop_length", 120))
    valid = batch["valid_len"]
    if torch.is_tensor(valid):
        valid = valid.detach().reshape(-1).tolist()
    guard = max(0, int(guard_frames)) * hop
    out = []
    for i, vl in enumerate(valid):
        ni = min(int(vl) * hop, int(wav.shape[-1]))
        ni = max(1, ni - guard)
        out.append((i, ni))
    return out


def backup_disc_grad(d_params):
    """备份判别器当前累积梯度（grad_accum>1 时保留，避免被 gen 步的清理误删）。"""
    return [p.grad.detach().clone() if p.grad is not None else None for p in d_params]


def _grads_finite(params):
    """梯度是否全部有限（fp16 溢出时 GradScaler 会跳过 step）。

    审查残留项：旧实现在 scaler 跳过 step 后仍更新 EMA，使 EMA 朝「本应被更新
    却因 inf/nan 未更新」的参数靠拢。这里在 step 前探测梯度，只在有限时更新 EMA。
    """
    for p in params:
        if p.grad is not None and not torch.isfinite(p.grad).all():
            return False
    return True


def isolate_disc_grad(d_params, backup=None):
    """清除生成器对抗步污染到判别器的梯度。

    gen_adv 的 backward 会穿过判别器全部参数，使其累积非零梯度；这里在判别器
    backward 之前把它们清掉（恢复备份的合法 disc 累积梯度，无备份即置 None），
    保证 opt_d 的更新梯度只来自 disc step 本身。
    """
    if backup is None:
        backup = [None] * len(d_params)
    for p, g in zip(d_params, backup):
        p.grad = g


def resolve_voc_feat(model, batch, cfg):
    """Stage-J pred-mel 微调（vae_vocoder 文档）：把声码器条件从 GT mel 换成
    声学模型预测 mel，弥合 train/infer 的 mel 分布 gap。

    返回 (feat, feat_domain)：
    - voc_pred_mel_mix<=0（默认）→ (batch["acoustic"], "dB")，逐位旧行为；
    - >0 → 冻结声学模型前向得归一化域预测 mel，与 GT 归一化 mel 按 mix 混合，
      返回 (mixed_norm, "normalized")。vae_sifigan 后端支持 normalized 域；
      旧 sifigan 后端不支持 → 自动回退 dB 域（pred mel 反归一化到 dB）。

    声学前向用 no_grad（07 只训声码器），f0/voicing 用 score 预测（部署同构）。
    """
    mix = float(getattr(cfg.train, "voc_pred_mel_mix", 0.0) or 0.0)
    feat = batch["acoustic"]
    if mix <= 0:
        return feat, "dB"
    # GT mel 归一化到 O(1)：用 decoder 的单一真源统计量
    dec = model.decoder
    mean = dec.feat_mean.to(dtype=feat.dtype)      # [1,D,1]
    scale = dec.feat_scale.to(dtype=feat.dtype)
    gt_norm = (feat - mean) / scale
    with torch.no_grad():
        spk = model.speaker_embedding(batch=batch)
        T = feat.shape[-1]
        score = model.score_encoder.forward_200(
            batch["phn_id"], batch["phn_dur"], batch["note_pitch"], target_frames=T)
        fmask = model._frame_mask_200(batch.get("valid_len"), T)
        content = model.lyric_entry.infer(score["frame_hidden"], mask=fmask)
        pred_out = model.decoder.forward_200(
            content, score["f0_pred"], score["voicing_pred"], spk,
            frame_mask=fmask)
    pred_norm = pred_out["acoustic_norm"]
    mixed = (1.0 - mix) * gt_norm + mix * pred_norm
    arch = str(getattr(cfg.vocoder, "arch", "sifigan"))
    if arch == "vae_sifigan":
        return mixed, "normalized"
    # 旧后端不支持 normalized：反归一化回 dB
    return mixed * scale + mean, "dB"


def make_gen_step(stage="all"):
    """生成器步：mel45 + 源正则1（+ 可选 LSGAN 对抗 + feature matching）。"""
    def step_fn(model, batch, cfg, step):
        feat, feat_domain = resolve_voc_feat(model, batch, cfg)
        wav = batch["wav"].unsqueeze(1)
        # feat_domain 参数仅 VAE 后端支持；旧后端用签名探测兼容
        import inspect
        fwd_params = inspect.signature(model.vocoder.forward_with_source).parameters
        if "feat_domain" in fwd_params:
            wav_hat, source, _ = model.vocoder.forward_with_source(
                feat, batch["f0"], batch["voicing"], feat_domain=feat_domain)
        else:
            wav_hat, source, _ = model.vocoder.forward_with_source(
                feat, batch["f0"], batch["voicing"])
        # 审查 P1-8：逐条按 valid_len 截断算 mel——旧 max 截断让短句 padding 进入
        # 监督；guard 避开声码器膨胀卷积感受野污染的尾部。
        guard_frames = int(getattr(cfg.train, "voc_rf_guard", 0))
        slices = _valid_slices(batch, wav, cfg, guard_frames)
        # 批3：VAE 后端用口径对齐 vendored 的归一化 log-mel(dB) L1（审查 P1-1）；
        # 旧 sifigan/legacy 后端保留线性 mel L1。
        arch = str(getattr(cfg.vocoder, "arch", "sifigan"))
        mel_fn = vae_logmel_loss if arch == "vae_sifigan" else mel_spectral_loss
        mel_vals = []
        for i, ni in slices:
            if ni < 2:
                continue
            mel_vals.append(mel_fn(wav_hat[i:i + 1, ..., :ni], wav[i:i + 1, ..., :ni], cfg))
        mel = (torch.stack(mel_vals).mean() if mel_vals
               else wav_hat.sum() * 0.0)
        # 审查 P3-4：旧实现按 batch 内 max valid 截整批 source，短句的 padding
        # 尾部仍进正则（平坦度被 padding 稀释）。改为逐条按各自有效长度截断再平均。
        n_valid_max = int(max(v for _, v in slices)) if slices else 1
        # 批3 P1-2：VAE 激励本就不应平坦（上游先验含正弦+噪声结构），源正则与
        # 预训练先验冲突；voc_lam_residual 默认 0 关闭。旧后端保留默认行为。
        lam_res = getattr(cfg.train, "voc_lam_residual", None)
        if lam_res is None:
            lam_res = 0.0 if arch == "vae_sifigan" else 1.0
        if lam_res > 0:
            reg_vals = [source_regularization(source[i:i + 1, ..., :ni], cfg)
                        for i, ni in slices if ni >= 2]
            reg = (torch.stack(reg_vals).mean() if reg_vals
                   else source.sum() * 0.0)
        else:
            reg = torch.zeros((), device=wav.device)
        loss = getattr(cfg.train, "voc_lam_mel", 45.0) * mel + lam_res * reg
        metrics = {"mel": float(mel.detach()), "residual": float(reg.detach()),
                   "valid_samples": n_valid_max}

        # 审查代码#2：VAE 重参数采样的 KL-to-prior 锚定。训练时 07 已调
        # set_deterministic(False)，wrapper 缓存 (mean, logs)；推理/EMA 无缓存返回 None 跳过。
        if arch == "vae_sifigan" and hasattr(model.vocoder, "kl_anchor_loss"):
            # 第七轮 Q12：帧级 valid_len 排除 padding，与 mel/adv 逐条截断同口径。
            kl = model.vocoder.kl_anchor_loss(valid_len=batch.get("valid_len"))
            if kl is not None:
                lam_kl = float(getattr(cfg.train, "voc_lam_kl", 0.0))
                if lam_kl > 0:
                    loss = loss + lam_kl * kl
                    metrics["kl_anchor"] = float(kl.detach())

        if _use_gan(stage, step, cfg):
            # 审查代码#1：与 disc step 对称，adv/FM 也逐条按 valid_len 截断。
            # 旧实现把 wav_hat 整段（含短句 padding 由填充 mel 生成的垃圾音频）喂给
            # 判别器，D 可借 padding 捷径判别，G 被迫把 padding 做得"像真的"。
            adv_vals, fm_vals, nfm = [], [], 0
            for i, ni in slices:
                if ni < 2:
                    continue
                d_fake_i, fm_fake_i = model.voc_disc(wav_hat[i:i + 1, ..., :ni])
                adv_vals.append(_lsgan_fake(d_fake_i))
                with torch.no_grad():
                    _, fm_real_i = model.voc_disc(wav[i:i + 1, ..., :ni])
                for fr, ff in zip(fm_real_i, fm_fake_i):
                    for a, b in zip(fr, ff):
                        fm_vals.append(F.l1_loss(b, a.detach()))
                        nfm += 1
            gen_adv = (sum(adv_vals) / len(adv_vals)) if adv_vals else wav_hat.sum() * 0.0
            fm = (sum(fm_vals) / nfm) if nfm else wav_hat.sum() * 0.0
            loss = loss + getattr(cfg.train, "voc_lam_adv", 1.0) * gen_adv \
                + cfg.train.lam_fm * fm
            metrics.update({"gen_adv": float(gen_adv.detach()), "fm": float(fm.detach())})
        return loss, metrics
    return step_fn


def make_disc_step():
    """判别器步：真样本判真、假样本判假；假样本由生成器无梯度产出。"""
    def step_fn(model, batch, cfg, step):
        feat, feat_domain = resolve_voc_feat(model, batch, cfg)
        wav = batch["wav"].unsqueeze(1)
        with torch.no_grad():
            import inspect
            fwd_params = inspect.signature(model.vocoder.forward_with_source).parameters
            if "feat_domain" in fwd_params:
                wav_hat, _, _ = model.vocoder.forward_with_source(
                    feat, batch["f0"], batch["voicing"], feat_domain=feat_domain)
            else:
                wav_hat, _, _ = model.vocoder.forward_with_source(
                    feat, batch["f0"], batch["voicing"])
        # 审查 P1-8：逐条按 valid_len 截真/假样本算 LSGAN，短句 padding 不进判别。
        guard_frames = int(getattr(cfg.train, "voc_rf_guard", 0))
        slices = _valid_slices(batch, wav, cfg, guard_frames)
        d_losses = []
        for i, ni in slices:
            if ni < 2:
                continue
            d_real, _ = model.voc_disc(wav[i:i + 1, ..., :ni])
            d_fake, _ = model.voc_disc(wav_hat[i:i + 1, ..., :ni].detach())
            d_losses.append(_lsgan_disc(d_real, d_fake))
        loss = (torch.stack(d_losses).mean() if d_losses else wav.sum() * 0.0)
        return loss, {"disc_loss": float(loss.detach()),
                      "valid_samples": max((v for _, v in slices), default=1)}
    return step_fn


def build_ema(vocoder, device):
    """生成器 EMA 副本（不参与梯度，eval 模式）。

    不用 copy.deepcopy(module)：weight_norm 的 weight 是非叶张量，deepcopy 会失败。
    这里用同配置重建 + 深拷贝 state_dict（只含叶张量）。
    """
    cfg = getattr(vocoder, "cfg", None)
    if cfg is None:
        raise ValueError("EMA 需要 vocoder.cfg 以重建副本")
    ema = type(vocoder)(cfg)
    ema.load_state_dict(copy.deepcopy(vocoder.state_dict()))
    ema = ema.to(device)
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


@torch.no_grad()
def ema_update(ema, vocoder, decay):
    for p_ema, p in zip(ema.parameters(), vocoder.parameters()):
        p_ema.mul_(decay).add_(p.detach(), alpha=1.0 - decay)


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__), __doc__)
    p.add_argument("--stage", choices=["warmup", "disc", "joint", "all"], default="all")
    p.add_argument("--pretrained", default=None,
                   help="预训练权重路径（官方 SiFi-GAN 或 VAE-SiFiGAN；覆盖配置。"
                        "vae_sifigan 构造时已加载自带 checkpoint，传此参数会显式重载）")
    p.add_argument("--unfreeze", action="store_true",
                   help="专家建议 2026-12-16：第一版默认冻结 VAE-SiFiGAN（cfg.vocoder.frozen=true 时跳过训练）；"
                        "确需微调时传此开关")
    args = p.parse_args()
    cfg, dataset, loader, model = build(args)

    # D15：本脚本强依赖 forward_with_source / 80维 log-mel(dB) 特征域
    # （sifigan 与 vae_sifigan 均支持），legacy 无该接口。
    arch = getattr(cfg.vocoder, "arch", "sifigan")
    if arch not in ("sifigan", "vae_sifigan"):
        raise SystemExit(
            f"[vocoder][error] 07 仅支持 vocoder.arch=sifigan/vae_sifigan，当前为 {arch!r}；"
            "LegacySVSGenerator 没有 forward_with_source，无法做声码器微调。"
        )
    # 专家建议 2026-12-16：第一版完全冻结成熟 VAE-SiFiGAN。默认跳过训练；
    # 训练声学模型只需 mel，验证时才调用声码器。先做 GT mel+GT F0 极限测试；
    # 确需适配时按 V1 mel Adapter → V2 少量 filter → V3 蒸馏 的顺序升级。
    if bool(getattr(cfg.vocoder, "frozen", False)) and not args.unfreeze:
        print("[vocoder] cfg.vocoder.frozen=true：按专家建议第一版冻结 VAE-SiFiGAN，跳过微调。"
              " 请先做 GT mel + GT F0 极限测试；确需微调加 --unfreeze（或 --overrides vocoder.frozen=false）。")
        return

    # --device 真实生效：请求 CUDA 但不可用时退回 CPU 并显式告警
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print(f"[vocoder][warn] 请求 {args.device} 但 CUDA 不可用，退回 CPU")
        args.device = "cpu"
    device = torch.device(args.device)
    model = model.to(device)

    # 冻结声学侧，只训声码器
    for m in [model.score_encoder, model.audio_entry, model.lyric_entry,
              model.decoder, model.disc, model.spk_encoder, model.identity_bridge,
              model.domain_adapter]:
        if m is None:
            continue
        for q in m.parameters():
            q.requires_grad_(False)

    pretrain = args.pretrained or getattr(cfg.vocoder, "pretrained", None)
    first_reinit = bool(getattr(cfg.vocoder, "first_layer_reinit", True))
    load_report = None
    if pretrain:
        # 2026-12-19 审计：先加载（load_pretrained 在 first_reinit 时跳过 input_conv），
        # 再按配置重初始化官方 43 维输入域的第一层。顺序不可颠倒：先 reinit 再 load
        # 会让「是否重初始化」取决于键名过滤而非配置，且无法确认冻结发生在其后。
        load_report = model.vocoder.load_pretrained(pretrain)
        if arch == "sifigan" and first_reinit:
            model.vocoder.reinit_first_layer()
            print("[vocoder] 先 load 再 reinit_first_layer(input_conv)：该层未从 ckpt 加载、"
                  "保持可训，不会被冻结成随机入口")
        elif arch == "vae_sifigan" and first_reinit:
            print("[vocoder] vae_sifigan.reinit_first_layer 为空操作（VAD 输入域与预训练一致），"
                  "未重初始化任何参数")
    else:
        if arch == "vae_sifigan":
            print("[vocoder] 未提供 --pretrained：vae_sifigan 构造时已加载自带 checkpoint，本次不显式重载")
        else:
            print("[vocoder] 警告：未提供 --pretrained，将从零初始化生成器（质量上限下降）")

    # 冻结/LoRA 语义审计：配置与实际行为不一致时显式告警（详见 svs.train.audit）。
    if bool(getattr(cfg.vocoder, "frozen", False)):
        print("[vocoder][WARN] cfg.vocoder.frozen=true 但本次 --unfreeze 微调生成器；"
              "正式训练应保持 frozen=true 且不传 --unfreeze")
    if bool(getattr(cfg.vocoder, "use_lora", False)):
        if arch == "vae_sifigan":
            print("[vocoder][WARN] vocoder.use_lora=true 但 vae_sifigan wrapper 不消费 LoRA"
                  "（lora_injected=0），此配置为死配置")
        else:
            print("[vocoder] use_lora=true：sifigan 后端 LoRA 已注入；"
                  "仅已加载官方权重的 base 冻结，A/B 矩阵可训")

    # 官方判别器权重可选加载：结构不同，失败绝不影响训练
    disc_pretrain = getattr(cfg.discriminator, "pretrained", None)
    if disc_pretrain:
        model.voc_disc.try_load_official_pretrained(disc_pretrain)

    # 生成器参数全部进 optimizer；sn.* / fn.* 通过 param group 分层 LR。
    # 只有真正加载进权重的键才享受 sn.* 极低 LR；预训练权重若全被 skip
    # （形状不匹配 / 键名对不上），必须按从零初始化处理，否则 sn.* 会被 1e-5 锁死。
    # vae_sifigan 的权重在 wrapper 构造时已从 vae_checkpoint 加载（load_report 为 None），
    # 必须认定已有预训练，否则会误用全局 LR 而非 encoder/decoder 分层 LR。
    has_pretrained = (arch == "vae_sifigan") or \
        bool(load_report and load_report.get("loaded", 0) > 0)
    if pretrain and not has_pretrained:
        print("[vocoder][warn] 预训练权重无任何键成功加载，按从零初始化训练："
              "所有层使用 cfg.train.lr，禁用分层 LR（sn.*/fn.* 不再区别对待）")
    if has_pretrained:
        g_params = model.vocoder.trainable_params(first_layer_reinit=first_reinit)
    else:
        model.vocoder.unfreeze_all()
        g_params = [p for p in model.vocoder.parameters() if p.requires_grad]
    g_params = [p for p in g_params if p.requires_grad]
    groups = model.vocoder.param_groups(first_layer_reinit=first_reinit)
    keep = {id(q) for q in g_params}
    leaked = [(n, p) for n, p in model.vocoder.named_parameters()
              if p.requires_grad and id(p) not in keep]
    if leaked:
        print(f"[vocoder] 冻结 {len(leaked)} 个未进 optimizer 的参数：{[n for n, _ in leaked[:3]]}...")
        for _, p in leaked:
            p.requires_grad_(False)

    src_lr = float(getattr(cfg.train, "voc_lr_source", cfg.train.lr)) if has_pretrained else cfg.train.lr
    filt_lr = float(getattr(cfg.train, "voc_lr_filter", cfg.train.lr)) if has_pretrained else cfg.train.lr
    opt_groups = []
    if groups["source"]:
        opt_groups.append({"params": groups["source"], "lr": src_lr})
    if groups["filter"]:
        opt_groups.append({"params": groups["filter"], "lr": filt_lr})
    # betas(0.5,0.9), wd=0（官方微调配置），不是 AdamW
    opt_g = Adam(opt_groups, lr=cfg.train.lr, betas=(0.5, 0.9), weight_decay=0.0)
    d_params = [p for p in model.voc_disc.parameters() if p.requires_grad]
    # 审查残留项：joint 阶段判别器作固定 critic，显式 requires_grad=False（此前仅靠
    # 不调 opt_d.step + isolate_disc_grad 清除污染实现，语义隐晦）。D 参数冻结不影响
    # 生成器对抗损失对 wav_hat 的梯度（autograd 对输入的导数不依赖参数 requires_grad）。
    if args.stage == "joint":
        set_requires_grad([model.voc_disc], False)
    opt_d = Adam(d_params, lr=cfg.train.lr, betas=(0.5, 0.9), weight_decay=0.0)
    # 二次评审 P0-5：07 路径此前没有调用 audit_parameters，重初始化后审计未闭环。
    # 这里在 load+reinit 之后、optimizer 建好之后调用，传入实际重初始化的参数名。
    from svs.train.audit import audit_parameters, print_param_audit, save_param_audit
    reinit_names = []
    if arch == "sifigan" and first_reinit and pretrain:
        reinit_names = [f"vocoder.{n}" for n, _ in model.vocoder.input_conv.named_parameters()]
    paudit = audit_parameters(model, cfg=cfg, optimizer=opt_g, context="07_vocoder",
                              reinitialized_names=reinit_names)
    print_param_audit(paudit)
    # out 目录在下方 os.makedirs(out) 才创建；先记入 payload，落盘时一并保存。
    # sn.*/fn.* 为官方 SiFi-GAN 键名；VAE-SiFiGAN wrapper 的等价分组是 encoder.*/decoder.*
    print(f"[vocoder] 分层 LR: sn.*/encoder.*={src_lr:.2e} ({len(groups['source'])} 张量), "
          f"fn.*/decoder.*={filt_lr:.2e} ({len(groups['filter'])} 张量)")
    accum = max(1, int(getattr(cfg.train, "grad_accum", 1)))
    # 第八轮 F15（P3）：旧 `max_steps // accum` 向下取整，当 accum 不整除时实际
    # 更新步数 > T_max，余弦走完后进入下一个周期、末端 LR 反弹。改用 ceil。
    import math as _math
    t_max = max(1, _math.ceil(int(cfg.train.max_steps) / accum))
    sched_g = CosineAnnealingLR(opt_g, T_max=t_max)
    sched_d = CosineAnnealingLR(opt_d, T_max=t_max)

    # AMP：仅 CUDA 生效，bf16 不需要 GradScaler，fp16 自动启用
    amp = bool(getattr(cfg.train, "amp", False)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if str(getattr(cfg.train, "amp_dtype", "bf16")).lower() == "bf16" \
        else torch.float16
    use_scaler = amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    def autocast():
        return torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp) \
            if amp else contextlib.nullcontext()

    ema = build_ema(model.vocoder, device)
    ema_decay = float(getattr(cfg.train, "voc_ema_decay", 0.999))
    grad_norm = float(getattr(cfg.train, "voc_grad_norm", 10.0))

    # ---- 完整恢复（TRAINING_PRE_TODO §3.2）：build() 已把 --ckpt 的 model 权重
    # 载入 model（挂在 model._resume_payload），这里续接 step/optimizer/scheduler
    # 相位/EMA。无 --ckpt 时 start_step=0，行为与旧版逐位一致。
    resume_payload = getattr(model, "_resume_payload", None)
    start_step = 0
    if isinstance(resume_payload, dict):
        start_step = max(0, int(resume_payload.get("step", 0) or 0))
        opt_state = resume_payload.get("optimizer")
        if opt_state is not None:
            try:
                opt_g.load_state_dict(opt_state)
                print(f"[vocoder] 恢复：opt_g 状态已恢复（step={start_step}）")
            except (RuntimeError, KeyError, ValueError, TypeError) as exc:
                print(f"[vocoder][warn] opt_g 状态恢复失败，从初始状态继续: {exc}")
        else:
            print("[vocoder][warn] checkpoint 未保存 optimizer 状态，opt_g 从初始状态继续")
        print("[vocoder][warn] ckpt 未保存 opt_d 状态（save_ckpt 只存 opt_g），判别器从初始状态继续")
        # CosineAnnealingLR 相位重建：调度按「更新次数」步进（T_max=ceil(max_steps/accum)），
        # 数据 step → 更新数 是纯函数；last_epoch 快进即与连续训练一致。
        start_updates = start_step // accum
        if start_updates > 0:
            for _sched in (sched_g, sched_d):
                _sched.last_epoch = start_updates - 1
                _sched.step()
        # EMA：ckpt 未单独保存 EMA 副本。vocoder_ema.pt（extra.ema=true）的 model
        # 权重本身即 EMA 权重 → build_ema 从已加载权重重建即连续；vocoder.pt 则
        # EMA 轨迹无法恢复，只能从当前权重重建（明确告警）。
        if (resume_payload.get("extra") or {}).get("ema"):
            print("[vocoder] 恢复：ckpt 为 EMA 权重（vocoder_ema.pt），EMA 教师由已加载权重重建，数值连续")
        else:
            print("[vocoder][warn] ckpt 未含 EMA 状态，EMA 教师从当前权重重建（EMA 轨迹不连续；"
                  "如需 EMA 续接请用 vocoder_ema.pt 或接受重建）")
        print(f"[vocoder] 恢复：从 step={start_step} 继续（max_steps={cfg.train.max_steps} 为总预算）")

    out = default_out(args, f"vocoder_{args.stage}")
    os.makedirs(out, exist_ok=True)
    save_param_audit(os.path.join(out, "param_audit.json"), paudit)
    gen_fn, disc_fn = make_gen_step(args.stage), make_disc_step()
    model.train()
    # Stage-J：冻结的声学模块切回 eval，避免 pred-mel 前向带 dropout 随机性。
    eval_frozen_modules(model, [m for m in (model.score_encoder, model.lyric_entry, model.decoder,
                                            model.spk_encoder, model.identity_bridge, model.domain_adapter,
                                            model.audio_entry, model.disc) if m is not None])
    # VAE-SiFiGAN：训练用重参数采样 z=mean+randn*exp(logs)（VAE 核心），
    # EMA 与部署路径仍用 posterior mean（确定性），避免训练/推理口径错配。
    if arch == "vae_sifigan" and hasattr(model.vocoder, "set_deterministic"):
        model.vocoder.set_deterministic(False)
        print("[vocoder] VAE 训练模式：重参数采样 z（推理仍用 posterior mean）")
    # 审查残留项：history 旧为无上限 list，max_steps=100k 会线性增长占内存；
    # 它从不写盘（train_stats.json 明确排除），故用定长 deque 只留最近 2000 条。
    from collections import deque
    history = deque(maxlen=2000)
    step, updates = start_step, start_updates if isinstance(resume_payload, dict) else 0
    t_start = time.perf_counter()
    pending_g = pending_d = False
    while step < cfg.train.max_steps:
        for raw in loader:
            if step >= cfg.train.max_steps:
                break
            batch = {k: v.to(device) for k, v in raw.items() if torch.is_tensor(v)}
            gan = _use_gan(args.stage, step, cfg)
            metrics = {}

            # ---- 生成器（独立前向 + 反向，梯度累积）----
            # gen_adv 的 backward 会污染判别器梯度：先备份 disc 侧合法累积量，
            # gen backward 之后立即隔离，只保留 disc step 自身的梯度。
            d_grad_backup = backup_disc_grad(d_params) if gan else None
            with autocast():
                g_loss, g_metrics = gen_fn(model, batch, cfg, step)
            scaler.scale(g_loss / accum).backward()
            if gan:
                isolate_disc_grad(d_params, d_grad_backup)
            pending_g = True
            metrics.update(g_metrics)

            # ---- 判别器（独立前向反向，假样本无梯度）----
            # joint 阶段：冻结判别器作固定 critic，只训生成器（与 disc 区分）。
            if gan and _train_disc(args.stage):
                with autocast():
                    d_loss, d_metrics = disc_fn(model, batch, cfg, step)
                scaler.scale(d_loss / accum).backward()
                pending_d = True
                metrics.update(d_metrics)

            is_update = (step + 1) % accum == 0 or step + 1 == cfg.train.max_steps
            if is_update:
                # fp16：两个优化器都 step 之前各自 unscale 一次，clip 用同一 scale；
                # scaler.update() 只能在所有 step 之后调用一次，否则 inf 时 D 侧
                # unscale 会用 G 侧更新后的新 scale，造成梯度错配。
                if use_scaler and pending_g:
                    scaler.unscale_(opt_g)
                if use_scaler and pending_d:
                    scaler.unscale_(opt_d)
                if pending_g:
                    # 审查残留项：fp16 溢出时 scaler.step 会跳过，EMA 不应跟着更新。
                    # 梯度有限性作为 EMA 更新前置条件（fp16 时已在上方 unscale_；
                    # bf16/CPU 无缩放，isfinite 判定同样成立）。
                    g_ok = _grads_finite(g_params)
                    torch.nn.utils.clip_grad_norm_(g_params, grad_norm)
                    scaler.step(opt_g)
                    sched_g.step()
                    if g_ok:
                        ema_update(ema, model.vocoder, ema_decay)
                    opt_g.zero_grad(set_to_none=True)
                    pending_g = False
                if pending_d:
                    torch.nn.utils.clip_grad_norm_(d_params, grad_norm)
                    scaler.step(opt_d)
                    sched_d.step()
                    opt_d.zero_grad(set_to_none=True)
                    pending_d = False
                if use_scaler:
                    scaler.update()
                updates += 1

            history.append({"step": step, "g_loss": float(g_loss.detach()), **metrics})
            if step % cfg.train.log_every == 0:
                print(f"[vocoder:{args.stage}] step={step} g_loss={g_loss.item():.4f} {metrics}")
            if cfg.train.save_every and step and step % cfg.train.save_every == 0:
                from svs.utils.io import save_ckpt
                save_ckpt(os.path.join(out, f"vocoder_{step}.pt"), model, opt_g, step)
            step += 1

    stats = {"sec_per_step": (time.perf_counter() - t_start) / max(1, step - start_step),
             "steps": step, "resumed_from": start_step, "steps_run": step - start_step,
             "updates": updates, "stage": args.stage,
             "lr_source": src_lr, "lr_filter": filt_lr, "history": history}
    from svs.utils.io import save_ckpt
    save_ckpt(os.path.join(out, "vocoder.pt"), model, opt_g, step)
    # EMA 权重：只替换 vocoder.* 键，其余模块保持原样
    ema_sd = ema.state_dict()
    final_sd = {
        k: (ema_sd[k[len("vocoder."):]].detach().cpu()
            if k.startswith("vocoder.") and k[len("vocoder."):] in ema_sd
            else v.detach().cpu())
        for k, v in model.state_dict().items()
    }
    torch.save({"model": final_sd, "step": step,
                "optimizer": opt_g.state_dict(), "extra": {"ema": True}},
               os.path.join(out, "vocoder_ema.pt"))
    with open(os.path.join(out, "train_stats.json"), "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in stats.items() if k != "history"}, fh, indent=2)
    print(f"[vocoder:{args.stage}] 完成，sec/step={stats['sec_per_step']:.4f}，"
          f"EMA 已保存，目录={out}")


if __name__ == "__main__":
    main()
