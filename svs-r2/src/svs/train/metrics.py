"""验证指标（专家 2026-12-19 评审问题 5/8）：dB 域 mel / F0 / voicing / 时长 / 边界。

与训练损失（归一化域 L1，便于优化）互补，本模块全部给出可解释的原始域指标：
  - 声学重建：原始 dB 域 mel MAE、低/高频分区 MAE、LSD(dB)、Δmel MAE、
    瞬态（onset/boundary）区域误差、静音区域误差、有声/无声区域误差；
  - F0 / voicing：voiced-frame F0 RMSE (cents)、F0 correlation、voicing P/R/F1、
    octave error rate、unvoiced FPR；
  - duration / boundary：音素 duration MAE（帧/ms）、MAPE(%)、boundary F1、
    onset 位置误差（边界概率质心 vs 真值边界质心）；
  - 分组：按 source / singer / reference 是否回退目标自身，输出核心指标分面。
所有 mask 严格按 valid_len 截断（排除 padding）；空子集返回 0.0（对应计数 key 为 0）。

**单位契约（2026-12-19 二次评审 P0-1/P0-2，强制）**：
1. `pred_db/target_db` 必须是 **dB 域**（VAE logmsp(dB) 原始量级，约 -140..0），
   不能是训练用的归一化域 `(x-μ)/σ`。调用方必须先用 `denormalize_acoustic()` 反归一化；
   `compute_validation_metrics` 的 `acoustic_domain` 默认 "unknown" 会直接 raise，
   必须显式传 "db" 或 "normalized"；非 db 时不返回 `*_db` 键（改 `*_native`），
   并输出 `acoustic_domain_code=0` + `db_metrics_valid=0`，评审无法误用。
2. `f0_pred/f0_gt` 必须是 **Hz**（score_encoder 的 `f0_pred_hz` 字段，batch["f0"] 亦为 Hz）。
   `f0_unit` 参数固定为 "hz"，其它单位直接 raise；`f0_unit_suspected` 标记疑似 semitone/octave
   输入（值域明显不在 Hz 范围），防止 log(pred/gt) 静默算出错误 cents。
3. `f0_corr` 在常数序列时统计量不可定义：保留 0.0 兼容旧聚合，**必须**同时看
   `f0_corr_valid`（0/1），valid=0 时 f0_corr 无意义，不得解读为"零相关"。
"""
from __future__ import annotations

import math
import re

import torch

# 分组统计只保留核心指标，避免 validation history 按 source×singer 爆炸。
DEFAULT_GROUP_KEYS = (
    "mel_mae_db", "mel_mae_low_db", "mel_mae_high_db", "lsd_db",
    "delta_mel_mae_db", "mel_mae_transient_db", "mel_mae_silence_db",
    "f0_rmse_cents", "f0_corr", "f0_corr_valid", "voicing_f1", "unvoiced_fpr",
    "duration_mae_frames", "duration_mae_ms",
    "duration_short_count", "duration_long_count",
    "duration_mae_short_frames", "duration_mae_long_frames",
    "boundary_f1", "boundary_f1_event_tol1",
    "boundary_gt_event_count", "boundary_pred_event_count",
    "onset_error_frames", "valid_frame_count", "segment_length_sec", "fallback_ratio",
)


# ---------------------------------------------------------------------------
# 域/单位工具（P0-1/P0-2）：归一化域 -> dB 域反归一化是"指标入口"职责。
# ---------------------------------------------------------------------------
def _as_band_tensor(value, channels, device, dtype=torch.float32):
    """把 mean/scale 规整为 [1,C,1]；支持标量 / [C] / [1,C,1] / [C,1] / [1,C]。

    返回 None 表示形状/类型不匹配（不是合法逐带统计量）。
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) != channels:
            return None
        t = torch.as_tensor(value, dtype=dtype, device=device)
    elif torch.is_tensor(value):
        t = value.to(dtype=dtype, device=device)
    else:
        try:
            t = torch.as_tensor(float(value), dtype=dtype, device=device)
        except (TypeError, ValueError):
            return None
    if t.numel() == 1:
        return t.reshape(1, 1, 1).expand(1, channels, 1)
    if t.dim() == 1 and t.numel() == channels:
        return t.reshape(1, channels, 1)
    if t.dim() == 2 and channels in t.shape and 1 in t.shape:
        return t.reshape(1, channels, 1)
    if t.dim() == 3 and tuple(t.shape) == (1, channels, 1):
        return t
    return None


def resolve_acoustic_stats(cfg, channels):
    """从 cfg.data.vae_mean/vae_scale 取逐带统计量，返回 (mean,scale,ok)。

    ok=False（缺 stats / 维度不符 / [-inf,inf] 非有限）时 mean=0、scale=1（恒等），
    调用方必须把 `acoustic_domain` 标为 "normalized"，不得把结果当 dB 门。
    """
    d = getattr(cfg, "data", None) if cfg is not None else None
    mean = getattr(d, "vae_mean", None) if d is not None else None
    scale = getattr(d, "vae_scale", None) if d is not None else None
    m = _as_band_tensor(mean, channels, torch.device("cpu"))
    s = _as_band_tensor(scale, channels, torch.device("cpu"))
    ok = (m is not None and s is not None and bool(torch.isfinite(m).all())
          and bool(torch.isfinite(s).all()) and bool((s > 0).all()))
    if not ok:
        return 0.0, 1.0, False
    return m, s, True


def denormalize_acoustic(x_norm, mean, scale):
    """归一化域 -> dB 域：`x_db = x_norm * scale + mean`。

    mean/scale 支持标量 / [C] / [1,C,1] / [C,1] / [1,C]（见 `_as_band_tensor`）。
    传入恒等 (0,1) 时逐位返回原张量（无 stats 的兼容路径，但输出不应标 dB）。
    """
    channels = x_norm.shape[1]
    m = _as_band_tensor(mean, channels, x_norm.device, x_norm.dtype)
    s = _as_band_tensor(scale, channels, x_norm.device, x_norm.dtype)
    if m is None:
        m = torch.zeros(1, channels, 1, device=x_norm.device, dtype=x_norm.dtype)
    if s is None:
        s = torch.ones(1, channels, 1, device=x_norm.device, dtype=x_norm.dtype)
    return x_norm * s + m


def _check_f0_unit(f0_pred, f0_gt, f0_unit):
    """F0 单位契约：只接受 Hz；同时检查 pred 与 gt 值域，返回 (pred, gt, suspected)。

    suspected=1 表示任一输入疑似 semitone/octave（非零值 99 分位 <= 24）。
    不硬编码 40Hz 下限（极低男声/特殊数据会误伤），仅标记 + 真实数据门复核。
    """
    if str(f0_unit).lower() != "hz":
        raise ValueError(
            f"[metrics] f0_unit={f0_unit!r} 不支持；F0 RMSE(cents) 只接受 Hz 输入 "
            "(score['f0_pred_hz'] / batch['f0'])，semitone/octave 必须先转 Hz")
    suspected = 0.0
    for name, x in (("f0_pred", f0_pred), ("f0_gt", f0_gt)):
        if x is None or not torch.is_tensor(x):
            continue
        pos = x.detach().float()[x.detach().float() > 0]
        if pos.numel() > 0:
            hi = float(torch.quantile(pos, 0.99))
            if hi <= 24.0:
                suspected = 1.0
    return f0_pred, f0_gt, suspected


def _safe_label(x):
    s = str(x) if x is not None else "unknown"
    s = re.sub(r"[^0-9A-Za-z_.-]+", "_", s)
    return s or "unknown"


def _mask_2d(valid_len, B, T, device):
    if valid_len is None:
        return torch.ones(B, T, dtype=torch.bool, device=device)
    vl = torch.as_tensor(valid_len, device=device).reshape(-1).long()
    if vl.numel() == 1 and B > 1:
        vl = vl.expand(B)
    pos = torch.arange(T, device=device).unsqueeze(0)
    return pos < vl.unsqueeze(1)


def _mean_masked(x, mask, eps=1e-8):
    """x: [B,T] 或 [B,D,T]；mask: [B,T] bool。"""
    m = mask.to(x.dtype)
    if x.dim() == 3:
        m = m.unsqueeze(1)
        denom = m.sum() * x.shape[1] + eps
    else:
        denom = m.sum() + eps
    if float(mask.sum()) == 0:
        return 0.0
    return float((x * m).sum() / denom)


def _f0_corr(pred, gt):
    """返回 (corr, valid)。常数序列统计量不可定义：corr=0.0 但 valid=0。

    保留 0.0 是为兼容旧聚合/JSON（NaN 会被 Trainer 丢弃），但评审必须同时读
    `f0_corr_valid`——valid=0 时 corr 无意义，不得解读为"预测与真值零相关"。
    """
    if pred.numel() < 2:
        return 0.0, 0.0
    p = pred - pred.mean()
    g = gt - gt.mean()
    den = torch.sqrt((p * p).sum() * (g * g).sum())
    if float(den) <= 1e-12:
        return 0.0, 0.0
    return float((p * g).sum() / den), 1.0


def _event_centers(mask_1d):
    """从 [T] bool 取连续 True 段的中心索引（事件级 onset 位置）。"""
    centers = []
    t = mask_1d.detach().cpu()
    i, n = 0, int(t.numel())
    while i < n:
        if bool(t[i]):
            j = i
            while j + 1 < n and bool(t[j + 1]):
                j += 1
            centers.append((i + j) / 2.0)
            i = j + 1
        else:
            i += 1
    return centers


def _event_f1(pred_mask, gt_mask, tol_frames=1.0):
    """事件级 F1：把连续 True 段折叠为事件中心，两侧容差 ±tol_frames 帧匹配。

    逐帧 F1 对平滑 boundary target（radius=1 平滑标签）会把"位置偏移 1 帧"误判成
    FP+FN；事件级 ±1 帧对歌声起音更有解释力。两者同时输出，不互相替代。
    """
    pc, gc = _event_centers(pred_mask), _event_centers(gt_mask)
    if not pc and not gc:
        return 0.0, 0.0, 0.0
    if not pc or not gc:
        return 0.0, 0.0, 0.0
    used = set()
    tp = 0
    for g in gc:
        best, best_i = float("inf"), -1
        for i, p in enumerate(pc):
            if i in used:
                continue
            d = abs(p - g)
            if d < best:
                best, best_i = d, i
        if best_i >= 0 and best <= float(tol_frames):
            used.add(best_i)
            tp += 1
    prec = tp / len(pc)
    rec = tp / len(gc)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return float(prec), float(rec), float(f1)


def _core_metrics(
    pred_db, target_db, mask,
    f0_pred=None, f0_gt=None, voicing_pred=None, voicing_gt=None,
    dur_pred=None, dur_gt=None, phn_id=None,
    boundary_logits=None, boundary_target=None,
    silence_db_threshold=-70.0, octave_error_cents=600.0,
    frame_rate=200.0, boundary_event_tol_frames=1.0,
):
    """单组（无分面）核心指标。pred_db/target_db 必须是 dB 域（见模块契约）。"""
    B, D, T = pred_db.shape
    out = {}
    diff = (pred_db - target_db).abs()                                 # [B,D,T]
    frame_err = diff.mean(dim=1)                                       # [B,T]

    out["mel_mae_db"] = _mean_masked(diff, mask)
    split = max(1, D // 2)
    out["mel_mae_low_db"] = _mean_masked(diff[:, :split], mask)
    out["mel_mae_high_db"] = _mean_masked(diff[:, split:], mask) if D > split else 0.0
    # LSD(dB)：逐帧 sqrt(mean_bins((pred-target)^2)) 再对有效帧平均
    sq = (pred_db - target_db).pow(2).mean(dim=1).clamp_min(0.0).sqrt()  # [B,T]
    out["lsd_db"] = _mean_masked(sq, mask)

    # Δmel MAE（dB 域一阶时序差分）
    if T > 1:
        dp = pred_db[..., 1:] - pred_db[..., :-1]
        dt = target_db[..., 1:] - target_db[..., :-1]
        m2 = mask[:, 1:] & mask[:, :-1]
        out["delta_mel_mae_db"] = _mean_masked((dp - dt).abs().mean(dim=1), m2)
        flux = (dt.abs().mean(dim=1))                                   # [B,T-1]
    else:
        m2 = torch.zeros_like(mask)
        out["delta_mel_mae_db"] = 0.0
        flux = torch.zeros(B, 0, device=pred_db.device)

    # 区域划分：有声 / 无声 / 静音 / 瞬态（边界标签；缺省用谱通量 top-decile）
    if voicing_gt is not None:
        voiced = mask & (voicing_gt > 0.5)
    elif f0_gt is not None:
        voiced = mask & (f0_gt > 0)
    else:
        voiced = torch.zeros_like(mask)
    unvoiced = mask & (~voiced)
    out["mel_mae_voiced_db"] = _mean_masked(frame_err, voiced)
    out["mel_mae_unvoiced_db"] = _mean_masked(frame_err, unvoiced)

    target_energy = target_db.mean(dim=1)                              # [B,T] dB 均值
    silence = mask & (target_energy <= float(silence_db_threshold))
    if int(silence.sum()) == 0 and int(mask.sum()) > 0:
        # 没有低于绝对阈值的帧时，取有效帧能量最低 10% 作为静音代理（至少 1 帧）
        flat_idx = torch.nonzero(mask.reshape(-1), as_tuple=False).reshape(-1)
        vals = target_energy.reshape(-1)[flat_idx]
        k = max(1, int(math.ceil(vals.numel() * 0.1)))
        thr = torch.topk(vals, k=k, largest=False).values.max()
        silence = mask & (target_energy <= thr)
        out["silence_proxy_quantile"] = 1.0
    else:
        out["silence_proxy_quantile"] = 0.0
    out["mel_mae_silence_db"] = _mean_masked(frame_err, silence)

    transient = None
    if boundary_target is not None:
        bt = boundary_target[:B, :T] > 0.5
        transient = mask & bt
    if transient is None or int(transient.sum()) == 0:
        if flux.shape[-1] > 0 and int(m2.sum()) > 0:
            vals = flux[m2]
            k = max(1, int(math.ceil(vals.numel() * 0.1)))
            thr = torch.topk(vals, k=min(k, vals.numel()), largest=True).values.min()
            tmask = flux >= thr
            transient = torch.zeros_like(mask)
            transient[:, :-1] = tmask
            transient &= mask
        else:
            transient = torch.zeros_like(mask)
    out["mel_mae_transient_db"] = _mean_masked(frame_err, transient)
    out["mel_mae_onset_db"] = out["mel_mae_transient_db"]

    # ---- F0 / voicing ----
    if f0_pred is not None and f0_gt is not None:
        f0p = f0_pred[:B, :T].float()
        f0g = f0_gt[:B, :T].float()
        gt_voiced = mask & (f0g > 0)
        if voicing_gt is not None:
            gt_voiced = gt_voiced & (voicing_gt[:B, :T] > 0.5)
        pred_voiced = (voicing_pred[:B, :T] > 0.5) if voicing_pred is not None else (f0p > 0)
        f0mask = gt_voiced & pred_voiced & (f0p > 0)
        out["f0_eval_frame_count"] = float(int(f0mask.sum()))
        if int(f0mask.sum()) > 0:
            cents = 1200.0 / math.log(2.0) * torch.log(
                f0p[f0mask].clamp_min(1e-6) / f0g[f0mask].clamp_min(1e-6))
            rmse = torch.sqrt(cents.pow(2).mean())
            out["f0_rmse_cents"] = float(rmse)
            out["f0_mae_cents"] = float(cents.abs().mean())
            corr, corr_valid = _f0_corr(f0p[f0mask], f0g[f0mask])
            out["f0_corr"] = corr
            out["f0_corr_valid"] = corr_valid
            out["f0_octave_error_rate"] = float((cents.abs() >= float(octave_error_cents)).float().mean())
        else:
            out["f0_rmse_cents"] = 0.0
            out["f0_mae_cents"] = 0.0
            out["f0_corr"] = 0.0
            out["f0_corr_valid"] = 0.0
            out["f0_octave_error_rate"] = 0.0
    else:
        out["f0_eval_frame_count"] = 0.0
        out["f0_rmse_cents"] = 0.0
        out["f0_mae_cents"] = 0.0
        out["f0_corr"] = 0.0
        out["f0_corr_valid"] = 0.0
        out["f0_octave_error_rate"] = 0.0

    if voicing_pred is not None and voicing_gt is not None:
        vp = voicing_pred[:B, :T] > 0.5
        vg = voicing_gt[:B, :T] > 0.5
        tp = int((vp & vg & mask).sum())
        fp = int((vp & (~vg) & mask).sum())
        fn = int(((~vp) & vg & mask).sum())
        tn = int(((~vp) & (~vg) & mask).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        out["voicing_precision"] = float(prec)
        out["voicing_recall"] = float(rec)
        out["voicing_f1"] = float(f1)
        out["unvoiced_fpr"] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        out["voicing_accuracy"] = float((tp + tn) / max(1, tp + fp + fn + tn))
    else:
        out["voicing_precision"] = 0.0
        out["voicing_recall"] = 0.0
        out["voicing_f1"] = 0.0
        out["unvoiced_fpr"] = 0.0
        out["voicing_accuracy"] = 0.0

    # ---- duration ----
    if dur_pred is not None and dur_gt is not None:
        dp_ = dur_pred.float()
        dg_ = dur_gt.float()
        if phn_id is not None:
            pid = phn_id[:dp_.shape[0], :dp_.shape[1]]
            pmask = (pid != 0) | (dg_ > 0)
        else:
            pmask = torch.ones_like(dg_, dtype=torch.bool)
        out["duration_valid_count"] = float(int(pmask.sum()))
        if int(pmask.sum()) > 0:
            err = (dp_[pmask] - dg_[pmask]).abs()
            out["duration_mae_frames"] = float(err.mean())
            out["duration_mae_ms"] = float(err.mean() * 1000.0 / float(frame_rate))
            out["duration_mape_pct"] = float(
                (err / dg_[pmask].clamp_min(1e-6)).mean() * 100.0)
            # 极短音素（<=2 帧@200Hz=10ms）MAPE 会爆炸：单列短/长分组 MAE，
            # 避免 MAPE 一项掩盖真实误差；padding 规则 pmask=(pid!=0)|(dur>0)
            # 保证真实 silence 音素（有 dur）不被误排除。
            short = pmask & (dg_ <= 2.0)
            long = pmask & (dg_ > 2.0)
            # err 已在上方用 pmask 抽成 1D；这里用布尔向量对 err 再次抽样，
            # 需先把 short/long 的 2D mask 经同一 pmask 抽成 1D。
            short_1d = (dg_ <= 2.0)[pmask]
            long_1d = (dg_ > 2.0)[pmask]
            out["duration_short_count"] = float(int(short.sum()))
            out["duration_long_count"] = float(int(long.sum()))
            out["duration_mae_short_frames"] = float(err[short_1d].mean()) if int(short.sum()) else 0.0
            out["duration_mae_long_frames"] = float(err[long_1d].mean()) if int(long.sum()) else 0.0
        else:
            out["duration_mae_frames"] = 0.0
            out["duration_mae_ms"] = 0.0
            out["duration_mape_pct"] = 0.0
            out["duration_short_count"] = 0.0
            out["duration_long_count"] = 0.0
            out["duration_mae_short_frames"] = 0.0
            out["duration_mae_long_frames"] = 0.0
    else:
        out["duration_valid_count"] = 0.0
        out["duration_mae_frames"] = 0.0
        out["duration_mae_ms"] = 0.0
        out["duration_mape_pct"] = 0.0
        out["duration_short_count"] = 0.0
        out["duration_long_count"] = 0.0
        out["duration_mae_short_frames"] = 0.0
        out["duration_mae_long_frames"] = 0.0

    # ---- boundary F1 + onset 位置误差 ----
    if boundary_logits is not None and boundary_target is not None:
        bl = boundary_logits[:B, :T].float()
        bt_ = boundary_target[:B, :T].float()
        prob = torch.sigmoid(bl) * mask.float()
        bpred = (prob > 0.5) & mask
        bgt = (bt_ > 0.5) & mask
        tp = int((bpred & bgt).sum())
        fp = int((bpred & (~bgt)).sum())
        fn = int(((~bpred) & bgt).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        out["boundary_precision"] = float(prec)
        out["boundary_recall"] = float(rec)
        out["boundary_f1"] = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        # 事件级 F1：平滑标签逐帧 F1 会把 ±1 帧偏移误判为 FP+FN；
        # 折叠为 onset 事件中心后按 ±tol_frames 容差匹配，歌声起音更可解释。
        ep, er, ef = 0.0, 0.0, 0.0
        for i in range(B):
            p_ep, p_er, p_ef = _event_f1(
                bpred[i], bgt[i], tol_frames=float(boundary_event_tol_frames))
            ep += p_ep; er += p_er; ef += p_ef
        out["boundary_precision_event_tol1"] = float(ep / max(1, B))
        out["boundary_recall_event_tol1"] = float(er / max(1, B))
        out["boundary_f1_event_tol1"] = float(ef / max(1, B))
        # 事件数量统计 + 最小事件间隔约束：连续 True 段折叠为一个事件，
        # 间隔 <tol_frames 的近邻事件无法区分（greedy 一对一匹配），需在报告中明示。
        out["boundary_gt_event_count"] = float(sum(
            len(_event_centers(bgt[i])) for i in range(B)) / max(1, B))
        out["boundary_pred_event_count"] = float(sum(
            len(_event_centers(bpred[i])) for i in range(B)) / max(1, B))
        # onset 位置误差：pred/GT 边界概率质量质心差（帧）
        t_idx = torch.arange(T, device=pred_db.device, dtype=torch.float32).unsqueeze(0)
        gt_sum = (bt_ * mask.float()).sum(dim=1)
        pr_sum = prob.sum(dim=1)
        errs = []
        for i in range(B):
            if float(gt_sum[i]) > 0 and float(pr_sum[i]) > 0:
                gc = float((t_idx[0] * bt_[i] * mask[i].float()).sum() / gt_sum[i])
                pc = float((t_idx[0] * prob[i]).sum() / pr_sum[i])
                errs.append(abs(pc - gc))
        out["onset_error_frames"] = float(sum(errs) / len(errs)) if errs else 0.0
        out["onset_error_ms"] = float(out["onset_error_frames"] * 1000.0 / float(frame_rate))
    else:
        out["boundary_precision"] = 0.0
        out["boundary_recall"] = 0.0
        out["boundary_f1"] = 0.0
        out["boundary_precision_event_tol1"] = 0.0
        out["boundary_recall_event_tol1"] = 0.0
        out["boundary_f1_event_tol1"] = 0.0
        out["boundary_gt_event_count"] = 0.0
        out["boundary_pred_event_count"] = 0.0
        out["onset_error_frames"] = 0.0
        out["onset_error_ms"] = 0.0

    # ---- 计数 ----
    out["valid_frame_count"] = float(int(mask.sum()))
    # 分段长度（秒）：按每条样本的有效帧均值统计，供分 source/singer 报告。
    out["segment_length_sec"] = float(mask.sum(dim=1).float().mean() / float(frame_rate))
    out["voiced_frame_count"] = float(int(voiced.sum()))
    out["unvoiced_frame_count"] = float(int(unvoiced.sum()))
    out["silence_frame_count"] = float(int(silence.sum()))
    out["transient_frame_count"] = float(int(transient.sum()))
    return out


def _slice_first(x, idx, B):
    if torch.is_tensor(x) and x.dim() >= 1 and x.shape[0] == B:
        return x[idx]
    return x


def compute_validation_metrics(
    pred_db, target_db, valid_len=None, *,
    f0_pred=None, f0_gt=None, voicing_pred=None, voicing_gt=None,
    dur_pred=None, dur_gt=None, phn_id=None,
    boundary_logits=None, boundary_target=None,
    silence_db_threshold=-70.0, octave_error_cents=600.0,
    frame_rate=200.0, groups=None, group_keys=DEFAULT_GROUP_KEYS,
    ref_fallback=None, acoustic_domain="unknown", f0_unit="hz",
    boundary_event_tol_frames=1.0,
):
    """计算验证指标字典（值均为 Python float）。

    pred_db/target_db: [B,D,T]。**必须由调用方先 `denormalize_acoustic()` 转成 dB 域**；
    `acoustic_domain` 是强制声明：必须是 "db" 或 "normalized"，默认 "unknown" 直接 raise，
    杜绝旧调用误把归一化域标成 dB。非 "db" 时输出 `acoustic_domain_code=0` +
    `db_metrics_valid=0`，且**不返回 `*_db` 键**（改为 `*_native`），评审无法误用。
    f0_pred/f0_gt: 帧级 [B,T] **Hz**（仅接受 f0_unit="hz"）；dur/phn: 音素级 [B,L]。
    groups: 可选 [{"prefix": "by_source", "ids": Tensor[B], "labels": {id: name}}...]，
            按组分别输出核心指标 `{prefix}/{label}/{metric}`。
    """
    ad = str(acoustic_domain).lower()
    if ad not in ("db", "normalized"):
        raise ValueError(
            f"[metrics] acoustic_domain={acoustic_domain!r} 必须显式声明为 'db' 或 "
            "'normalized'；默认 'unknown' 不接受，防止归一化域被误标成 dB 门")
    pred_db = pred_db.detach().float()
    target_db = target_db.detach().float()
    f0_pred, f0_gt, f0_suspected = _check_f0_unit(f0_pred, f0_gt, f0_unit)
    is_db = ad == "db"
    B, D, T = pred_db.shape
    device = pred_db.device
    mask = _mask_2d(valid_len, B, T, device)
    out = _core_metrics(
        pred_db, target_db, mask, f0_pred=f0_pred, f0_gt=f0_gt,
        voicing_pred=voicing_pred, voicing_gt=voicing_gt,
        dur_pred=dur_pred, dur_gt=dur_gt, phn_id=phn_id,
        boundary_logits=boundary_logits, boundary_target=boundary_target,
        silence_db_threshold=silence_db_threshold,
        octave_error_cents=octave_error_cents, frame_rate=frame_rate,
        boundary_event_tol_frames=boundary_event_tol_frames)
    # 域/单位诚实标记（数值化以便 Trainer 聚合/JSON 落盘）：
    # db_metrics_valid=1/acoustic_domain_code=1 表示 dB 域；0 表示归一化域，不得当 dB 门。
    # f0_unit_code=1 恒为 Hz（其它单位在 _check_f0_unit 已 raise）；suspected=1 需人工复核。
    out["acoustic_domain_code"] = 1.0 if is_db else 0.0
    out["db_metrics_valid"] = 1.0 if is_db else 0.0
    out["f0_unit_code"] = 1.0
    out["f0_unit_suspected"] = f0_suspected
    fb_ids = None
    if ref_fallback is not None:
        cand = torch.as_tensor(ref_fallback, device=device).reshape(-1)
        if cand.numel() == B:
            fb_ids = cand
            out["fallback_ratio"] = float((fb_ids > 0).float().mean())
    if groups:
        keys = set(group_keys or ())
        for grp in groups:
            ids = grp.get("ids")
            if ids is None:
                continue
            ids = torch.as_tensor(ids, device=device).reshape(-1)
            if ids.numel() != B:
                continue
            labels = grp.get("labels") or {}
            prefix = grp.get("prefix", "group")
            for gid in torch.unique(ids).tolist():
                idx = torch.nonzero(ids == int(gid), as_tuple=False).reshape(-1)
                if idx.numel() == 0:
                    continue
                sub = _core_metrics(
                    pred_db[idx], target_db[idx], mask[idx],
                    f0_pred=_slice_first(f0_pred, idx, B),
                    f0_gt=_slice_first(f0_gt, idx, B),
                    voicing_pred=_slice_first(voicing_pred, idx, B),
                    voicing_gt=_slice_first(voicing_gt, idx, B),
                    dur_pred=_slice_first(dur_pred, idx, B),
                    dur_gt=_slice_first(dur_gt, idx, B),
                    phn_id=_slice_first(phn_id, idx, B),
                    boundary_logits=_slice_first(boundary_logits, idx, B),
                    boundary_target=_slice_first(boundary_target, idx, B),
                    silence_db_threshold=silence_db_threshold,
                    octave_error_cents=octave_error_cents, frame_rate=frame_rate,
                    boundary_event_tol_frames=boundary_event_tol_frames)
                if fb_ids is not None:
                    # 分 source/singer 的 ref 回退比例（fallback 子集指标亦单独输出）。
                    sub["fallback_ratio"] = float((fb_ids[idx] > 0).float().mean())
                label = labels.get(int(gid), str(gid)) if isinstance(labels, dict) \
                    else (labels[int(gid)] if isinstance(labels, (list, tuple)) and int(gid) < len(labels)
                          else str(gid))
                label = _safe_label(label)
                for k, v in sub.items():
                    if not keys or k in keys:
                        out[f"{prefix}/{label}/{k}"] = float(v)
    # 二次评审 P1-12：非 dB 域不返回任何 `*_db` 键（含分组键），改名为 `*_native`，
    # 避免外部脚本不检查 db_metrics_valid 就误用 dB 字段。
    if not is_db:
        renamed = {}
        for k, v in out.items():
            if k.endswith("_db"):
                renamed[k[:-3] + "_native"] = v
            elif "/mel_mae_db" in k or k.endswith("/lsd_db"):
                renamed[k.replace("_db", "_native")] = v
            else:
                renamed[k] = v
        out = renamed
    return {k: float(v) for k, v in out.items()}
