"""6 维高层风格控制量的自监督反演（DESIGN_CONTROLS.md §8 / 清单第 1 步）。

从 WORLD 43 维物理特征 + F0 反演 SynthV 风格的连续控制曲线，**无需任何人工标注**。
所有反演目标都是物理量（非编造语义分），落盘到 npz 供 Step6 控制对齐训练使用。

落实审查定稿的 5 项物理/工程修正（v1.1）：
- breathiness：只在浊音段统计 bap 均值，清音帧线性插值（避免清辅音/底噪误判为气声）；
- tension：按音素类做因果滑动均值归一化，剥离元音固有谱倾斜；
- brightness：mcep 高阶取绝对值后在能量域求占比（避免正负抵消）；
- vib：先去颤音得 baseline，再对 4–8 Hz 残差做 FFT/最小二乘投影，落盘 f0_baseline；
- 归一化：全局 1%–99% 百分位映射到 [0,1]，见 fit/apply_control_normalizer。

帧率约定：mcep/bap/f0/voicing 为 200 Hz（T200），控制曲线 controls 为 50 Hz 主干帧率（T50）。
"""
from __future__ import annotations

import numpy as np

from svs.utils.f0 import hz_to_semitone, interpolate_voiced

CONTROL_NAMES = [
    "tension",
    "breathiness",
    "brightness",
    "vib_depth",
    "vib_rate",
    "energy",
]
CONTROL_DIM = len(CONTROL_NAMES)


def _moving_average(x: np.ndarray, win: int) -> np.ndarray:
    """居中滑动均值，边界 reflect 填充，长度不变。"""
    x = np.asarray(x, dtype=np.float64)
    if win <= 1:
        return x
    pad = win // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    kernel = np.ones(win, dtype=np.float64) / win
    return np.convolve(xp, kernel, mode="valid")[: len(x)]


def _downsample(x: np.ndarray, ds_factor: int) -> np.ndarray:
    """[T200] -> [T50]，尾帧补零后按 ds_factor 段均值，长度 = ceil(T/ds)。"""
    x = np.asarray(x, dtype=np.float32)
    n = int(np.ceil(len(x) / ds_factor))
    pad = n * ds_factor - len(x)
    if pad > 0:
        x = np.pad(x, (0, pad))
    return x.reshape(n, ds_factor).mean(axis=1).astype(np.float32)


def remove_vibrato(f0, voicing, frame_hop=120, sample_rate=24000, baseline_win_ms=200):
    """去颤音：对 F0 做居中滑窗平滑得 baseline，残差 = 音分偏差。

    返回 (f0_baseline[T], residual_cents[T], voiced[bool T])。
    f0_baseline 在清音帧置 0，供第 3 步「Baseline F0 + 滑块 = 目标 F0」训练用。
    """
    f0 = np.asarray(f0, dtype=np.float64).reshape(-1)
    voiced = np.asarray(voicing).reshape(-1) > 0.5
    frame_rate = float(sample_rate) / float(frame_hop)
    win = max(5, int(round(baseline_win_ms / 1000.0 * frame_rate)))
    f0_i = interpolate_voiced(f0)
    cents = np.zeros_like(f0_i)
    ok = f0_i > 0
    cents[ok] = 1200.0 * np.log2(f0_i[ok] / 440.0)
    baseline_cents = _moving_average(cents, win)
    residual = cents - baseline_cents
    residual[~voiced] = 0.0
    f0_baseline = 440.0 * 2.0 ** (baseline_cents / 1200.0)
    f0_baseline[~voiced] = 0.0
    return f0_baseline.astype(np.float32), residual.astype(np.float32), voiced


def _vibrato_params(residual_cents, voiced, frame_hop=120, sample_rate=24000,
                    win_ms=300.0, fmin=4.0, fmax=8.0):
    """4–8 Hz 带内估计逐帧颤音深度（音分）与速率（Hz）。

    每帧取 ±150ms 窗，0 均值化、Hanning 加窗、零填充 FFT 取主峰频率；
    再由最小二乘投影 A*sin+B*cos 求幅度作为深度，避免 FFT 泄漏导致的幅度偏差。
    """
    res = np.asarray(residual_cents, dtype=np.float64)
    T = len(res)
    depth = np.zeros(T, dtype=np.float32)
    rate = np.zeros(T, dtype=np.float32)
    frame_rate = float(sample_rate) / float(frame_hop)
    win = max(16, int(round(win_ms / 1000.0 * frame_rate)))
    nfft = max(256, 2 ** int(np.ceil(np.log2(win * 4))))
    freqs = np.fft.rfftfreq(nfft, 1.0 / frame_rate)
    band = (freqs >= fmin) & (freqs <= fmax)
    if not band.any():
        return depth, rate
    band_freqs = freqs[band]
    win_fn = np.hanning(win)
    for i in range(T):
        if not voiced[i]:
            continue
        lo = max(0, i - win // 2)
        hi = min(T, lo + win)
        if hi - lo < win // 2:
            continue
        seg = res[lo:hi].copy()
        vseg = voiced[lo:hi]
        if vseg.sum() < max(4, (hi - lo) // 4):
            continue
        seg[~vseg] = 0.0
        seg -= seg.mean()
        if np.abs(seg).sum() < 1e-6:
            continue
        n = len(seg)
        wf = win_fn if n == win else np.hanning(n)
        spec = np.abs(np.fft.rfft(seg * wf, n=nfft))
        bspec = spec[band]
        k = int(np.argmax(bspec))
        if bspec[k] <= 1e-9:
            continue
        f_peak = float(band_freqs[k])
        t = np.arange(n) / frame_rate
        design = np.stack([np.sin(2 * np.pi * f_peak * t),
                           np.cos(2 * np.pi * f_peak * t)], axis=1)
        coef, *_ = np.linalg.lstsq(design, seg, rcond=None)
        depth[i] = float(np.hypot(coef[0], coef[1]))
        rate[i] = f_peak
    return depth, rate


def invert_breathiness(bap, voicing):
    """气声：bap 3 维均值，只在浊音段统计，清音帧线性插值。"""
    bap = np.asarray(bap, dtype=np.float64)
    voiced = np.asarray(voicing).reshape(-1) > 0.5
    T = bap.shape[1]
    bap_mean = bap.mean(axis=0)
    idx = np.arange(T)
    if voiced.sum() >= 2:
        bap_voiced_mean = np.interp(idx, idx[voiced], bap_mean[voiced])
    else:
        bap_voiced_mean = np.full(T, float(np.mean(bap_mean)))
    return bap_voiced_mean.astype(np.float32), bap_mean.astype(np.float32), voiced


def invert_tension(mcep, f0, voicing, phn_id=None, phn_dur=None, ds_factor=4,
                   group_win=20):
    """张力：mcep 低阶谱倾斜按音素类因果滑动均值归一化 + F0 相对音域项。"""
    mcep = np.asarray(mcep, dtype=np.float64)
    T = mcep.shape[1]
    tilt = mcep[1] - mcep[2] if mcep.shape[0] >= 3 else np.zeros(T)

    # 音素序列展开到 200 Hz（phn_dur 以 50 Hz 帧为单位）
    group_mean = _moving_average(tilt, group_win)  # 缺省：全局因果近似
    if phn_id is not None and phn_dur is not None:
        phn = np.asarray(phn_id, dtype=np.int64).reshape(-1)
        dur = np.asarray(phn_dur, dtype=np.float64).reshape(-1)
        reps = np.maximum(1, np.round(dur * ds_factor)).astype(np.int64)
        if len(reps) == len(phn) and reps.sum() > 0:
            phn_200 = np.repeat(phn, reps)[:T]
            if len(phn_200) < T:
                phn_200 = np.pad(phn_200, (0, T - len(phn_200)), constant_values=-1)
            group_mean = np.zeros(T, dtype=np.float64)
            for pid in np.unique(phn_200):
                positions = np.where(phn_200 == pid)[0]
                vals = tilt[positions]
                csum = np.cumsum(vals)
                for j, pos in enumerate(positions):
                    lo = max(0, j - group_win + 1)
                    prev = csum[lo - 1] if lo > 0 else 0.0
                    group_mean[pos] = (csum[j] - prev) / (j - lo + 1)
    tilt_norm = tilt - group_mean

    # F0 相对音域项：半音相对说话人有效音域的位置，映射到 [0,1]
    voiced = np.asarray(voicing).reshape(-1) > 0.5
    semi = hz_to_semitone(np.asarray(f0, dtype=np.float64))
    v_semi = semi[voiced & (semi > 0)]
    if v_semi.size >= 2:
        lo, hi = np.percentile(v_semi, 5), np.percentile(v_semi, 95)
        f0_rel = np.clip((semi - lo) / max(1e-3, hi - lo), 0.0, 1.0)
    else:
        f0_rel = np.zeros(T)
    return (np.tanh(tilt_norm) + 0.5 * f0_rel).astype(np.float32)


def invert_brightness(mcep):
    """明亮度：mcep 高阶绝对值能量占比，避免正负抵消。"""
    mcep = np.asarray(mcep, dtype=np.float64)
    hi = np.abs(mcep[25:40]).sum(axis=0)
    lo = np.abs(mcep[1:40]).sum(axis=0)
    return (hi / (lo + 1e-6)).astype(np.float32)


def invert_energy(mcep):
    """音量：mcep C0（WORLD 对数能量）。"""
    return np.asarray(mcep[0], dtype=np.float32)


def invert_controls(mcep, bap, f0, voicing, phn_id=None, phn_dur=None,
                    ds_factor=4, frame_hop=120, sample_rate=24000):
    """反演 6 维控制曲线。

    输入：mcep[mcep_dim,T200]、bap[bap_dim,T200]、f0/voicing[T200]、
          phn_id/phn_dur（音素与 50Hz 帧时长，可选）。
    返回 dict：
      controls_raw[6,T50]：未归一化控制曲线（审计/拟合归一化用）；
      bap_voiced_mean[T200]：浊音段 bap 均值（气声审计用）；
      f0_baseline[T200]：去颤音 baseline（第 3 步训练用）；
      vib_residual_cents[T200]：去颤音残差（颤音审计用）。
    """
    bap_voiced, bap_mean, voiced = invert_breathiness(bap, voicing)
    tension = invert_tension(mcep, f0, voicing, phn_id, phn_dur, ds_factor)
    brightness = invert_brightness(mcep)
    energy = invert_energy(mcep)
    f0_baseline, vib_residual, voiced2 = remove_vibrato(
        f0, voicing, frame_hop=frame_hop, sample_rate=sample_rate
    )
    depth, rate = _vibrato_params(
        vib_residual, voiced2, frame_hop=frame_hop, sample_rate=sample_rate
    )

    # 200 Hz -> 50 Hz 主干帧率，顺序与 CONTROL_NAMES 一致
    curves_200 = [tension, bap_voiced, brightness, depth, rate, energy]
    controls_raw = np.stack([_downsample(c, ds_factor) for c in curves_200], axis=0)
    return {
        "controls_raw": controls_raw.astype(np.float32),
        "bap_voiced_mean": np.asarray(bap_voiced, dtype=np.float32),
        "f0_baseline": np.asarray(f0_baseline, dtype=np.float32),
        "vib_residual_cents": np.asarray(vib_residual, dtype=np.float32),
        "bap_mean_all": np.asarray(bap_mean, dtype=np.float32),
    }


def fit_control_normalizer(raw_list, lo_pct=1.0, hi_pct=99.0, valid_lens=None):
    """拟合全局百分位归一化参数。

    raw_list: list of [6, T_i]，按维拼接后取 1%/99% 分位数。
    valid_lens: 可选，与 raw_list 等长的有效 50 Hz 帧数。提供时只统计每条
        曲线的前 valid_len 帧；否则尾帧补零（_downsample / collate padding）
        会把低分位污染成 0。不提供时保持旧行为（兼容既有调用）。
    返回 dict（可 JSON 序列化），scale 下限 1e-3 防止退化维除零放大噪声。
    """
    if valid_lens is not None and len(valid_lens) != len(raw_list):
        raise ValueError(f"valid_lens 长度 {len(valid_lens)} 与 raw_list {len(raw_list)} 不一致")
    parts = []
    for i, r in enumerate(raw_list):
        arr = np.asarray(r, dtype=np.float64).reshape(CONTROL_DIM, -1)
        if valid_lens is not None:
            v = int(valid_lens[i])
            if v <= 0:
                continue
            arr = arr[:, :min(v, arr.shape[1])]
        if arr.shape[1] > 0:
            parts.append(arr)
    if not parts:
        return {
            "controls_p01": [0.0] * CONTROL_DIM,
            "controls_p99": [1.0] * CONTROL_DIM,
            "controls_scale": [1.0] * CONTROL_DIM,
            "control_names": CONTROL_NAMES,
            "lo_pct": lo_pct, "hi_pct": hi_pct, "num_items": 0,
        }
    cat = np.concatenate(parts, axis=1)
    p01 = np.percentile(cat, lo_pct, axis=1)
    p99 = np.percentile(cat, hi_pct, axis=1)
    scale = np.maximum(p99 - p01, 1e-3)
    return {
        "controls_p01": p01.tolist(),
        "controls_p99": p99.tolist(),
        "controls_scale": scale.tolist(),
        "control_names": CONTROL_NAMES,
        "lo_pct": lo_pct, "hi_pct": hi_pct, "num_items": len(parts),
    }


def apply_control_normalizer(raw, normalizer):
    """[6,T] 原始曲线 -> [0,1] 归一化曲线，与推理端标量同量纲。"""
    raw = np.asarray(raw, dtype=np.float64)
    p01 = np.asarray(normalizer["controls_p01"], dtype=np.float64).reshape(CONTROL_DIM, 1)
    scale = np.asarray(normalizer["controls_scale"], dtype=np.float64).reshape(CONTROL_DIM, 1)
    return np.clip((raw - p01) / scale, 0.0, 1.0).astype(np.float32)
