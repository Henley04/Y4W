"""F0 / 清浊工具：日志域插值、半音转换、相对音域与速度分桶（审计与验收用）。"""
from __future__ import annotations

import numpy as np
import torch


def hz_to_semitone(f0, ref=440.0):
    f0 = np.asarray(f0)
    out = np.zeros_like(f0, dtype=np.float32)
    v = f0 > 0
    out[v] = 69.0 + 12.0 * np.log2(f0[v] / ref)
    return out


def semitone_to_hz(semi, ref=440.0):
    semi = np.asarray(semi)
    return ref * 2.0 ** ((semi - 69.0) / 12.0)


def interpolate_voiced(f0, method="linear"):
    """只对有声帧插值，避免静音段把 F0 拉到 0。"""
    f0 = np.asarray(f0, dtype=np.float32).copy()
    idx = np.arange(len(f0))
    v = f0 > 0
    if v.sum() < 2:
        return f0
    f0[~v] = np.interp(idx[~v], idx[v], f0[v])
    return f0


def note_octave_audit(note_pitch, phn_dur_frames50, f0_world_hz, ds_factor=4,
                      max_semitones=6.0, min_voiced_frames=2):
    """审查方案层#4：note 推导 F0 vs pyworld F0 的八度硬数据门。

    note_pitch[MIDI, L] 经 phn_dur[50Hz 帧, L] 展开到 200Hz，逐音素把 note_hz
    与该音素内 pyworld 有声帧的 F0 中位数比较：偏差 = |12*log2(note/median)|。
    偏差 > max_semitones（默认 6 半音）判该音素八度错——因 delta=tanh*0.12 仅
    能修 ±2 半音，八度错在数学上不可恢复，必须在数据侧屏蔽。

    返回 dict：
      bad_frac: 八度错音素数 / 有声可判音素数（0..1）；
      worst_semitones: 最大偏差；
      n_judged / n_bad: 计数；
      per_phoneme: 每个音素的半音偏差（无足够有声帧记 0）。
    min_voiced_frames：音素内 pyworld 有声帧少于此值则不判（辅音/清音帧跳过）。
    """
    note = np.asarray(note_pitch, dtype=np.float64).reshape(-1)
    dur = np.asarray(phn_dur_frames50, dtype=np.float64).reshape(-1)
    f0w = np.asarray(f0_world_hz, dtype=np.float64).reshape(-1)
    L = min(len(note), len(dur))
    dev = np.zeros(L, dtype=np.float64)
    judged = 0
    cursor = 0
    for i in range(L):
        # 审查 P3（第六轮）：零时长音素（padding/空音素）必须 n=0、不推进 cursor；
        # 旧 max(1,...) 让它偷走 1 帧，后续音素seg整体错位（实测 n_judged 0→1）。
        n = max(0, int(round(dur[i] * ds_factor)))
        seg = f0w[cursor:cursor + n]
        cursor += n
        voiced = seg[seg > 0]
        if note[i] <= 0 or len(voiced) < min_voiced_frames:
            continue
        note_hz = 440.0 * 2.0 ** ((note[i] - 69.0) / 12.0)
        med = np.median(voiced)
        if med <= 0:
            continue
        dev[i] = abs(12.0 * np.log2(note_hz / med))
        judged += 1
    n_bad = int((dev > max_semitones).sum())
    return {
        "bad_frac": (n_bad / judged) if judged else 0.0,
        "worst_semitones": float(dev.max()) if L else 0.0,
        "n_judged": judged, "n_bad": n_bad,
        "per_phoneme": dev,
    }


def bucket_by_relative_range_and_speed(f0, mora_per_sec, singer_f0_range=None):
    """分桶：绝对/相对高声区 × mora 速度 P90 以上；'high_fast' 单列。"""
    semi = hz_to_semitone(f0)
    high = np.nanmedian(semi) >= (singer_f0_range[1] - 0.25 * (singer_f0_range[1] - singer_f0_range[0])) \
        if singer_f0_range else np.nanmedian(semi) >= 67.0
    fast = mora_per_sec >= np.percentile(mora_per_sec, 90)
    return "high_fast" if high and fast else ("high" if high else ("fast" if fast else "mid"))
