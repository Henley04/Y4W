"""声学重建损失：80维 log-mel(dB) 重建（bap_dim=0 退化为纯 L1；旧 43维分组路径保留兼容）。"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def frame_mask(valid_len, total_frames, ds_factor=1):
    """由有效帧数(200Hz)构造 [B,1,T] 掩码；ds_factor>1 时转换到 50Hz。

    批4c 用法更新：200Hz 张量（acoustic/h2 边界头）用默认 ds_factor=1，
    valid_len 本身就是 200Hz；50Hz 张量（旧 boundary/frame_hidden）才传 ds_factor=4。
    新增 frame_mask_at_rate 明确按目标帧率表达，避免调用处混淆。
    """
    idx = torch.arange(total_frames, device=valid_len.device)[None, :]
    return (idx < (valid_len // ds_factor)[:, None]).unsqueeze(1)


def frame_mask_at_rate(valid_len_200, total_frames, target_frame_rate=200,
                       source_frame_rate=200):
    """批4c：按显式帧率构造掩码，替代隐含的 ds_factor 语义。

    valid_len_200 默认 200Hz；target_frame_rate=200（h2 边界头/acoustic）时
    无需任何整除；target_frame_rate=50 时才 //4。
    """
    ratio = source_frame_rate / target_frame_rate
    idx = torch.arange(total_frames, device=valid_len_200.device)[None, :]
    limit = (valid_len_200.float() / ratio).floor().long() if ratio != 1 else valid_len_200
    return (idx < limit[:, None]).unsqueeze(1)


def masked_mean(x, mask):
    channels = x.shape[1] if x.dim() == 3 else 1
    return (x * mask).sum() / (mask.sum() * channels + 1e-8)


def acoustic_reconstruction(
    pred, target, cfg=None, mcep_dim=None, bap_dim=None,
    mcep_mean=0.0, mcep_std=1.0, bap_mean=0.0, bap_std=1.0,
    lam_bap=5.0, logvar=None, lam_unc=0.1, mask=None,
):
    """声学重建：80维 log-mel(dB) 的 masked L1；旧 43维 mcep+bap 分组路径保留兼容。

    - 当前 mel 域（批1 P0-2）：bap_dim=0、mcep_dim=feat_dim=80。pred/target 是 dB 域，
      用 stats.json["vae"] 的 logmsp_mean/scale（cfg.data.vae_mean/vae_scale）归一化到
      O(1) 后算 masked L1——静音 -140dB 与有声 -20dB 不再等权，各 per-band 配平。
      缺 stats 时回退 0/1（兼容旧 ckpt，但量纲失衡，会告警）。bap_loss 恒为 0。
    - 旧 43维路径：bap_dim>0 时按 mcep(40)/bap(3) 分组归一化、bap 单独加权。
    - pred/target: [B, feat_dim, T]，返回 (loss, metrics)。
    """
    if cfg is not None:
        m = cfg.model
        mcep_dim = mcep_dim if mcep_dim is not None else int(getattr(m, "mcep_dim", pred.shape[1]))
        bap_dim = bap_dim if bap_dim is not None else int(getattr(m, "bap_dim", 0))
        t = getattr(cfg, "train", None)
        if t is not None:
            lam_bap = getattr(t, "lam_bap", lam_bap)
            lam_unc = getattr(t, "lam_unc", lam_unc)
        # 目标域统计量（由 01_extract_features.py stats.json 载入）；缺省 0/1
        d = getattr(cfg, "data", None)
        if d is not None:
            mcep_mean = getattr(d, "mcep_mean", mcep_mean)
            mcep_std = getattr(d, "mcep_std", mcep_std)
            bap_mean = getattr(d, "bap_mean", bap_mean)
            bap_std = getattr(d, "bap_std", bap_std)
    # 统计量可能是逐维列表 -> 转 tensor 广播
    if isinstance(mcep_mean, (list, tuple)):
        mcep_mean = torch.as_tensor(mcep_mean, device=pred.device).view(1, -1, 1)
    if isinstance(mcep_std, (list, tuple)):
        mcep_std = torch.as_tensor(mcep_std, device=pred.device).view(1, -1, 1)
    if isinstance(bap_mean, (list, tuple)):
        bap_mean = torch.as_tensor(bap_mean, device=pred.device).view(1, -1, 1)
    if isinstance(bap_std, (list, tuple)):
        bap_std = torch.as_tensor(bap_std, device=pred.device).view(1, -1, 1)
    mcep_dim = int(mcep_dim if mcep_dim is not None else pred.shape[1])
    bap_dim = int(bap_dim or 0)
    if bap_dim == 0:
        # mel 域（批1 P0-2）：用 VAE logmsp(dB) 统计量归一化后算 L1（良态、per-band 配平）。
        # cfg.data 的 mcep_mean/std 是 WORLD 40维统计量（旧路径），不能用；改用 vae_mean/scale。
        d = getattr(cfg, "data", None) if cfg is not None else None
        vmean = getattr(d, "vae_mean", None) if d is not None else None
        vscale = getattr(d, "vae_scale", None) if d is not None else None
        # 维度守卫必须对齐 pred 的实际通道数，而非 cfg.model.mcep_dim：
        # 后者可能来自另一个配置（如门测试用 base 的 80 维 stats 喂 feat_dim=8 的 pred），
        # 若按 mcep_dim 判定会让 (pred[8] - mean[80]) 广播崩溃。
        if (isinstance(vmean, (list, tuple)) and len(vmean) == pred.shape[1]
                and isinstance(vscale, (list, tuple)) and len(vscale) == pred.shape[1]):
            mcep_mean = torch.as_tensor(vmean, device=pred.device, dtype=pred.dtype).view(1, -1, 1)
            mcep_std = torch.as_tensor(vscale, device=pred.device, dtype=pred.dtype).view(1, -1, 1)
        else:
            # 缺 stats 或维度不匹配回退 0/1（兼容旧 ckpt；dB 域等权 L1 量纲失衡，build 已告警）
            mcep_mean, mcep_std = 0.0, 1.0
    elif isinstance(mcep_mean, (list, tuple)) and len(mcep_mean) != mcep_dim:
        # 旧路径也防一次维度误用（例如 43维 stats 喂给 80维 feat_dim）
        mcep_mean, mcep_std = 0.0, 1.0
    elif isinstance(bap_mean, (list, tuple)) and len(bap_mean) != bap_dim:
        bap_mean, bap_std = 0.0, 1.0
    if mask is None:
        mask = torch.ones_like(pred[:, :1, :])
    # 分组归一化到近似 N(0,1) 后再算 L1，避免量纲差异淹没 bap
    p_m, t_m = pred[:, :mcep_dim], target[:, :mcep_dim]
    if bap_dim > 0:
        p_b, t_b = pred[:, mcep_dim:mcep_dim + bap_dim], target[:, mcep_dim:mcep_dim + bap_dim]
        err_b = ((p_b - bap_mean) / bap_std - (t_b - bap_mean) / bap_std).abs()
        bap_loss = masked_mean(err_b, mask)
    else:
        bap_loss = torch.zeros((), device=pred.device)
    err_m = ((p_m - mcep_mean) / mcep_std - (t_m - mcep_mean) / mcep_std).abs()
    mcep_loss = masked_mean(err_m, mask)
    if logvar is None:
        loss = mcep_loss + lam_bap * bap_loss
        # 命名对齐（2026-12-19 评审§5）：mel 域 bap_dim=0 时实际是 80 维 log-mel L1，
        # 主键改名 mel_l1；保留 mcep_l1 别名仅供旧脚本/旧日志读取兼容。
        return loss, {"mel_l1": mcep_loss.item(), "mcep_l1": mcep_loss.item(),
                      "bap_l1": bap_loss.item()}
    # 【休眠分支：model.use_uncertainty 默认 false，此时 logvar 恒为 None】
    # 启用前必须先修正以下已知问题，当前不参与任何默认训练：
    # 1) err 覆盖全部 feat_dim 维，bap 已在 lam_bap*bap_loss 中计过一次 -> 双计；
    # 2) err 用未归一化的原始量纲，与上面分组归一化的 mcep/bap 不同量纲；
    # 3) logvar 仅由不确定性头输出，尚未做 1/43 通道的形状校验。
    # 审查 P2-7：lam_unc 此前读入却从不参与计算（死配置）。现作为 logvar 正则项
    # 系数真正接入（高斯 NLL 中 exp(-s)*err + s，s 的权重由 lam_unc 控制）。
    err = (pred - target).abs()
    loss = masked_mean(torch.exp(-logvar) * err + lam_unc * logvar, mask) \
        + lam_bap * bap_loss
    return loss, {
        "mel_l1": mcep_loss.item(), "mcep_l1": mcep_loss.item(),
        "bap_l1": bap_loss.item(),
        "unc_spread": logvar.detach().mean().item(),
    }


# 兼容别名：旧脚本 import mel_reconstruction 时仍可用，语义为 80维 log-mel(dB) 重建（兼容旧 43维路径）
def mel_reconstruction(pred, target, logvar=None, lam_unc=0.1, mask=None, cfg=None):
    return acoustic_reconstruction(pred, target, cfg=cfg, logvar=logvar, lam_unc=lam_unc, mask=mask)


def build_onset_weight(boundary, cfg, radius=2, boost=2.0, target_frames=None):
    """由 boundary 标签构造与声学输出同帧率的 onset 权重 [B,1,T]。

    - 音符起点（boundary=1）邻域 ±radius 帧给 boost 倍权重，其余为 1；
      短音符区（起点密集）因而获得更高的重建损失占比。
    - 全量200Hz：boundary 已是 200Hz，target_frames 应等于 pred.shape[-1]；
      不再用 ds_factor 推断（旧 50Hz boundary 场景可显式传 target_frames=T*ds）。
    """
    import torch.nn.functional as F
    if boundary.dim() == 2:
        b = boundary.unsqueeze(1)          # [B,1,T]
    else:
        b = boundary
    if target_frames is None:
        target_frames = b.shape[-1]
    up = F.interpolate(b, size=int(target_frames), mode="nearest")
    if radius > 0:
        k = 2 * radius + 1
        up = F.max_pool1d(F.pad(up, (radius, radius), mode="replicate"), k, stride=1)
    return 1.0 + boost * up                # [B,1,T]，基线 1，起点区 1+boost


def mel_delta_loss(pred, target, mask=None, vmean=0.0, vscale=1.0):
    """mel(dB) 一阶时间差分的 L1：约束 onset/边界处的时序变化（可控性）。

    - pred/target: [B,D,T] dB 域；先在归一化域求差分，避免 dB 静音值主导。
    - 返回标量；mask [B,1,T] 可选。

    注意：差分对常数偏置不敏感（零位恒等天然满足），只对"变化本身"施加约束，
    因此不会与能量类旋钮的静态增益冲突。
    """
    if isinstance(vmean, (list, tuple)):
        m = torch.as_tensor(vmean, device=pred.device, dtype=pred.dtype).view(1, -1, 1)
        s = torch.as_tensor(vscale, device=pred.device, dtype=pred.dtype).view(1, -1, 1)
        p, t = (pred - m) / s, (target - m) / s
    else:
        p, t = (pred - vmean) / vscale, (target - vmean) / vscale
    dp = p[..., 1:] - p[..., :-1]
    dt = t[..., 1:] - t[..., :-1]
    err = (dp - dt).abs()
    if mask is not None:
        m2 = mask[..., 1:] * mask[..., :-1]
        return (err * m2).sum() / (m2.sum() * err.shape[1] + 1e-8)
    return err.mean()


def mel_delta_delta_loss(pred, target, mask=None, vmean=0.0, vscale=1.0):
    """方案§4：mel(dB) 二阶时间差分（delta-delta）的 L1，约束加速度/短音符拐点。

    一阶 mel_delta_loss 只约束"变化本身"，二阶约束"变化的快慢"，覆盖极短辅音与
    起音/收音的加速度。与一阶同样在归一化域求差分，对常数与线性斜率不敏感，
    故不与能量旋钮/静态音高偏移冲突。
    """
    if isinstance(vmean, (list, tuple)):
        m = torch.as_tensor(vmean, device=pred.device, dtype=pred.dtype).view(1, -1, 1)
        s = torch.as_tensor(vscale, device=pred.device, dtype=pred.dtype).view(1, -1, 1)
        p, t = (pred - m) / s, (target - m) / s
    else:
        p, t = (pred - vmean) / vscale, (target - vmean) / vscale
    dp = p[..., 2:] - 2 * p[..., 1:-1] + p[..., :-2]
    dt = t[..., 2:] - 2 * t[..., 1:-1] + t[..., :-2]
    err = (dp - dt).abs()
    if mask is not None:
        m2 = mask[..., 2:] * mask[..., 1:-1] * mask[..., :-2]
        return (err * m2).sum() / (m2.sum() * err.shape[1] + 1e-8)
    return err.mean()


def onset_aware_reconstruction(pred, target, cfg=None, boundary=None,
                               onset_weight=None, mask=None, lam_delta=0.1,
                               onset_radius=2, onset_boost=2.0, **kw):
    """批4a：onset 加权重建 + mel delta 损失。

    在既有归一化域 masked L1 之上：
    - onset 区误差乘 onset_weight（起点附近 1+boost），强化短音符/边界；
    - 追加 lam_delta * mel_delta_loss，强化时序变化响应。
    返回的 metrics 额外含 onset_share_before/after（短音符区损失占比，供门量化）。
    """
    base_loss, metrics = acoustic_reconstruction(pred, target, cfg=cfg, mask=mask, **kw)
    t_cfg = getattr(cfg, "train", None) if cfg is not None else None
    lam_delta2 = float(getattr(t_cfg, "lam_delta2", 0.0)) if t_cfg is not None else 0.0
    if boundary is None and onset_weight is None:
        d1 = mel_delta_loss(pred, target)
        extra = lam_delta2 * mel_delta_delta_loss(pred, target)
        metrics = dict(metrics)
        metrics["delta_l1"] = float(d1.detach())
        metrics["delta2_l1"] = float(extra.detach()) if lam_delta2 > 0 else 0.0
        return base_loss + lam_delta * d1 + extra, metrics
    if onset_weight is None:
        onset_weight = build_onset_weight(boundary, cfg, radius=onset_radius,
                                          boost=onset_boost, target_frames=pred.shape[-1])
    onset_weight = onset_weight.to(pred.device, dtype=pred.dtype)
    if onset_weight.dim() == 2:
        onset_weight = onset_weight.unsqueeze(1)
    # 逐元素归一化域误差（与 acoustic_reconstruction 同口径）。
    # 维度守卫：vae_mean/vae_scale 是 80 维单一真源统计量；feat_dim 不同（如 smoke=8）
    # 或配置缺 stats 时不能用它，否则 (pred[8] - m[80]) 广播报错。与
    # acoustic_reconstruction 的 `len(vmean)==mcep_dim` 守卫保持一致。
    d = getattr(cfg, "data", None) if cfg is not None else None
    vmean = getattr(d, "vae_mean", 0.0) if d is not None else 0.0
    vscale = getattr(d, "vae_scale", 1.0) if d is not None else 1.0
    C = pred.shape[1]
    if not (isinstance(vmean, (list, tuple)) and len(vmean) == C
            and isinstance(vscale, (list, tuple)) and len(vscale) == C):
        vmean, vscale = 0.0, 1.0
    if isinstance(vmean, (list, tuple)):
        m = torch.as_tensor(vmean, device=pred.device, dtype=pred.dtype).view(1, -1, 1)
        s = torch.as_tensor(vscale, device=pred.device, dtype=pred.dtype).view(1, -1, 1)
        p, t = (pred - m) / s, (target - m) / s
    else:
        p, t = (pred - vmean) / vscale, (target - vmean) / vscale
    err = (p - t).abs()
    if mask is None:
        mask = torch.ones_like(pred[:, :1, :])
    on = onset_weight > (1.0 + 1e-6)       # 起点增强区
    denom = mask.sum() * err.shape[1] + 1e-8
    share_before = ((err * mask * on.to(err.dtype)).sum() /
                    (err * mask).sum().clamp_min(1e-8))
    weighted = (err * onset_weight * mask).sum() / (
        (onset_weight * mask).sum() * err.shape[1] + 1e-8)
    share_after = ((err * onset_weight * mask * on.to(err.dtype)).sum() /
                   (err * onset_weight * mask).sum().clamp_min(1e-8))
    delta = mel_delta_loss(pred, target, mask=mask, vmean=vmean, vscale=vscale)
    delta2 = (mel_delta_delta_loss(pred, target, mask=mask, vmean=vmean, vscale=vscale)
              if lam_delta2 > 0 else delta.sum() * 0.0)
    loss = weighted + lam_delta * delta + lam_delta2 * delta2
    metrics = dict(metrics)
    metrics.update({
        "onset_l1": float(weighted.detach()),
        "delta_l1": float(delta.detach()),
        "delta2_l1": float(delta2.detach()),
        "onset_share_before": float(share_before.detach()),
        "onset_share_after": float(share_after.detach()),
    })
    return loss, metrics


def short_time_loss(pred_aux, target_mel, mask=None):
    """短时辅助监督（专家建议 2026-12-16）：分带能量 / 短窗 RMS / 正向谱通量。

    pred_aux: [B,5,T] 解码器辅助头输出；target_mel: [B,D,T] dB 目标；
    mask: [B,1,T] 有效帧掩码。目标由 svs.utils.short_features 从 mel 直接计算。
    """
    from svs.utils.short_features import short_time_targets
    tgt = short_time_targets(target_mel).to(pred_aux.dtype)
    if tgt.shape[-1] != pred_aux.shape[-1]:
        tgt = F.interpolate(tgt, size=pred_aux.shape[-1], mode="nearest")
    err = F.smooth_l1_loss(pred_aux, tgt, reduction="none")
    if mask is None:
        return err.mean()
    denom = mask.sum() * pred_aux.shape[1] + 1e-8
    return (err * mask).sum() / denom


def boundary_bce_loss(logits, target, mask=None, class_balanced=True,
                      neg_weight=0.5, return_metrics=True):
    """边界 BCE（支持 hard 0/1 与 soft 标签；正负分别归一化）。

    公式（soft 权重保留边界中心/边缘差异，不再用 target>0.5 硬二分）：
        L+ = sum(valid * y * BCE) / (sum(valid * y) + eps)
        L- = sum(valid * (1-y) * BCE) / (sum(valid * (1-y)) + eps)
        L  = L+ + neg_weight * L-
    hard 0/1 标签时与“正样本 mean + λ_- * 负样本 mean”逐位等价。
    logits/target: [B,T]（或 [B,1,T] 自动 squeeze）；mask: [B,T] / [B,1,T] bool。
    无正样本时 L+ = 0（保留计算图的零张量）；无负样本时 L- = 0。
    """
    lg = logits.squeeze(1) if logits.dim() == 3 else logits
    tg = target.to(device=lg.device, dtype=lg.dtype)
    tg = tg.squeeze(1) if tg.dim() == 3 else tg
    if tg.shape != lg.shape:
        raise ValueError(f"[boundary_loss] logits {tuple(lg.shape)} != target {tuple(tg.shape)}")
    elem = F.binary_cross_entropy_with_logits(lg, tg, reduction="none")
    if mask is None:
        valid = torch.ones_like(tg)
    else:
        vm = mask.to(device=lg.device, dtype=lg.dtype)
        if vm.dim() == 3:
            vm = vm.squeeze(1)
        valid = (vm > 0).to(lg.dtype)
    y = tg.clamp(0.0, 1.0) if class_balanced else tg
    pos_w = y * valid
    neg_w = (1.0 - y) * valid
    eps = 1e-8
    valid_sum = valid.sum()
    raw_mean = (elem * valid).sum() / (valid_sum + eps)
    if not class_balanced:
        loss = raw_mean
        pos_loss = neg_loss = loss * 0.0
        if return_metrics:
            return loss, {"boundary_raw": float(raw_mean.detach()),
                          "boundary_pos_ratio": float((pos_w.sum() / (valid_sum + eps)).detach()),
                          "boundary_pos_loss": 0.0, "boundary_neg_loss": 0.0,
                          "boundary_balance_mode": 0.0}
        return loss
    pos_s = pos_w.sum()
    neg_s = neg_w.sum()
    pos_loss = (elem * pos_w).sum() / (pos_s + eps)
    neg_loss = (elem * neg_w).sum() / (neg_s + eps)
    loss = pos_loss + float(neg_weight) * neg_loss
    if return_metrics:
        return loss, {
            "boundary_raw": float(raw_mean.detach()),
            "boundary_pos_loss": float(pos_loss.detach()),
            "boundary_neg_loss": float(neg_loss.detach()),
            "boundary_pos_ratio": float((pos_s / (valid_sum + eps)).detach()),
            "boundary_neg_weight": float(neg_weight),
            "boundary_balance_mode": 1.0,
        }
    return loss


def schedule_prob(step, total, start, end):
    """线性退火：真值条件概率从 start 过渡到 end。"""
    if total <= 0:
        return start
    t = min(1.0, max(0.0, step / max(1, total)))
    return start + (end - start) * t


def resolve_aux_lambdas(cfg):
    """拆分 λ_f0 -> λ_pitch / λ_voicing / λ_duration（2026-12-19 评审问题 1）。

    兼容旧配置：若未显式给出新键，从旧 `lam_f0` 推导等效默认值：
      λ_pitch = λ_f0，λ_voicing = λ_f0，λ_duration = 0.1 * λ_f0
    （默认 lam_f0=0.5 时等价于 0.5 / 0.5 / 0.05）。cfg 可为 cfg 或 cfg.train。
    """
    tr = cfg.train if hasattr(cfg, "train") else cfg
    lam_f0 = float(getattr(tr, "lam_f0", 0.5))
    return {
        "pitch": float(getattr(tr, "lam_pitch", lam_f0)),
        "voicing": float(getattr(tr, "lam_voicing", lam_f0)),
        "duration": float(getattr(tr, "lam_duration", 0.1 * lam_f0)),
    }


def resolve_mel_loss_weights(cfg):
    """损失消融开关（2026-12-19 评审实验 3）。

    loss_variant:
      - "a"/"l1"/"l1_only"   : A 纯 L1
      - "b"/"l1_delta"       : B L1 + Δ1 + Δ2
      - "c"/"l1_short"       : C L1 + short
      - "d"/"full"（默认）   : D 当前完整组合
    返回 {variant, delta1, delta2, short} 的实际生效权重（已乘入开关）。
    """
    tr = cfg.train if hasattr(cfg, "train") else cfg
    variant = str(getattr(tr, "loss_variant", "full") or "full").strip().lower()
    lam_d1 = float(getattr(tr, "lam_delta", 0.0))
    lam_d2 = float(getattr(tr, "lam_delta2", 0.0))
    lam_short = float(getattr(tr, "lam_short", 0.1)) \
        if bool(getattr(tr, "use_short_loss", False)) else 0.0
    if variant in ("a", "l1", "l1_only"):
        lam_d1 = lam_d2 = lam_short = 0.0
    elif variant in ("b", "l1_delta", "l1+delta", "l1+d"):
        lam_short = 0.0
    elif variant in ("c", "l1_short", "l1+short"):
        lam_d1 = lam_d2 = 0.0
    elif variant in ("d", "full"):
        pass
    else:
        raise ValueError(
            f"[loss] 未知 loss_variant={variant!r}（支持 A/l1、B/l1_delta、C/l1_short、D/full）")
    return {"variant": variant, "delta1": lam_d1, "delta2": lam_d2, "short": lam_short}
