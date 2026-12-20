#!/usr/bin/env python3
"""Step 1（离线）：按版本缓存 SSL 单元、F0、清浊、可信区间、80维 log-mel(dB) 重建目标、参考 mel。

- --synthetic：写出形状正确的 npz + manifest，供全流程打通与 smoke。
- 真实模式：从 manifest(audio_path, singer_id) 读音频，计算 mel 与 pyworld dio+stonemask F0；
  SSL 离散单元必须由 --ssl-cmd 指定的外部提取器产出（本脚本不伪造 SSL）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

try:
    from torchaudio.functional import resample as _ta_resample
except Exception:                                    # 环境相关：缺 torchaudio 时走线性回退
    _ta_resample = None

import shlex
import subprocess


def run_cmd_template(template, **kwargs):
    """审查 P2-4：命令模板用 shlex 分词 + subprocess list（shell=False），
    避免音频路径含空格/分号等 shell 元字符被解释注入。

    2026-12-17 Windows 修复：直接把真实路径 format 进模板再 shlex.split(posix=True)
    会把 `D:\\a\\b.wav` 的反斜杠当转义符吃掉（Windows 全路径必坏）。这里先给占位符
    换成无特殊字符的哨兵再分词，最后把原始参数值填回单个 argv token：
    路径含空格/反斜杠/引号都按单参数原样传递；静态部分的引号仍由 shlex 处理。
    """
    sentinels = {}
    tpl = template
    for i, (k, v) in enumerate(kwargs.items()):
        s = f"__ARG{i}__"
        tpl = tpl.replace("{" + k + "}", s)
        sentinels[s] = str(v)
    if os.name == "nt":
        args = shlex.split(tpl, posix=False)
        args = [a[1:-1] if len(a) >= 2 and a[0] == a[-1] and a[0] in "\"'" else a
                for a in args]
    else:
        args = shlex.split(tpl)
    args = [sentinels.get(a, a) if a in sentinels else a for a in args]
    # 兼容占位符嵌在更长 token 里的模板（如 --out={out}）
    out_args = []
    for a in args:
        for s, v in sentinels.items():
            if s in a:
                a = a.replace(s, v)
        out_args.append(a)
    args = out_args
    if not args:
        raise ValueError(f"空命令: {template!r}")
    return subprocess.run(args, check=False).returncode


from scripts_common import add_common_args
from svs.config import load_config, resolve_config_path
from svs.data.dataset import write_manifest
from svs.data.synthetic import synthesize_batch_numpy
from svs.data.reference import build_reference_selection   # ref 选择单一真源（审计复用）
from svs.data.control_inversion import (
    CONTROL_NAMES, CONTROL_DIM, invert_controls,
    fit_control_normalizer, apply_control_normalizer,
)
from svs.utils.audio import wav_to_mel
from svs.utils.duration import frames_to_ms

# VAE-SiFiGAN 的 vendored 提取器：acoustic 必须与 checkpoint 的 log-mel(dB) 口径一致
_THIRD_PARTY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "vaesifigan"
)
if _THIRD_PARTY not in sys.path:
    sys.path.insert(0, _THIRD_PARTY)
from vaesifigan.utils.features import log_mel_spectrogram, low_cut_filter


def extract_vae_logmel(wav_np, sr, cfg, n_frames=None):
    """24k 波形 -> [80, T] log-mel(dB)，口径与 VAE-SiFiGAN checkpoint 完全一致。

    70Hz 高通 FIR -> librosa hann(fft=1024, hop=120, win=1024, reflect pad)
    -> 20*log10(clip(mel, 1e-7))。hop=120 对应 200Hz，与 WORLD 帧网格同源；
    STFT/highpass 边界可能导致帧数差 ±1，调用方取 min 后对齐并补零到 Tframes。
    """
    audio = low_cut_filter(np.asarray(wav_np, dtype=np.float64).reshape(-1), int(sr), 70)
    logmsp = log_mel_spectrogram(
        audio, int(sr), fft_size=1024, hop_size=120, win_length=1024,
        num_mels=int(getattr(cfg.model, "feat_dim", 80)), fmin=0, fmax=12000,
    )  # [T_mel, 80]；base 配置 feat_dim=80 即 VAE checkpoint 输入域
    if n_frames is not None:
        logmsp = logmsp[:n_frames]
    return logmsp.T.astype(np.float32)  # [80, T_mel]


def segment_starts(n_samples, sr, cfg):
    """旧版固定窗切分（保留兼容/测试）；真实路径改用 phrase_segments_from_align。

    2026-12-17：整曲数据不再用固定 5.12s 窗，而是按标注静音切乐句；GTSinger
    等已预切分数据整段不切（manifest presegmented=1 / CLI --presegmented）。
    """
    d = getattr(cfg, "data", None)
    seg_sec = float(getattr(d, "segment_sec", 0) or 0)
    if seg_sec <= 0:
        return [(0, None)]   # 旧行为：调用方按 Taudio 截前窗
    win = max(1, int(round(seg_sec * sr)))
    stride_sec = float(getattr(d, "segment_stride_sec", 0) or 0)
    stride = win if stride_sec <= 0 else max(1, int(round(stride_sec * sr)))
    starts = list(range(0, max(1, n_samples - win + 1), stride))
    # 尾部余量（<win）必须覆盖，否则 3 分钟曲尾部 0.8s 被丢弃（反向测试抓到）。
    # 回退一个重叠窗覆盖尾部；重叠对滑窗增广无害，且保证 100% 音频进入训练。
    if starts and starts[-1] + win < n_samples:
        tail = n_samples - win
        if tail > starts[-1]:
            starts.append(tail)
    if not starts:
        starts = [0]
    return [(s, win) for s in starts]


def phrase_segments_from_align(phn, dur_frames50, n_samples, sr, cfg):
    """整曲按标注静音(pau/sil)切完整乐句，绝不在音素发音中间切。

    - 只在 `pau/sil`（含旧数据 phn_id=0 且 dur>0）静音段内选择切点；
    - 长静音中间丢弃，只保留 `edge_silence_sec` 的句首/句尾上下文；
    - 相邻乐句仅在有声区间合并后不超过 `segment_sec` 时合并；
    - 单乐句超过 `segment_sec` 时优先在内部静音中点切，无静音才退到
      音素边界（仍不切入非静音音素内部）。
    返回 [(start_sample, win_samples), ...]；无有效非静音音素时返回 []。
    """
    from svs.data.phone_vocab import PAD_ID, SIL_ID, PAU_ID
    phn = np.asarray(phn).reshape(-1)
    d = np.maximum(np.asarray(dur_frames50, dtype=np.float64).reshape(-1), 0.0)
    n = min(len(phn), len(d))
    if n == 0:
        return []
    phn, d = phn[:n], d[:n]
    if float(d.sum()) <= 0:
        return []
    starts = np.cumsum(d) - d
    ends = np.cumsum(d)
    total_f = float(ends[-1])
    is_pause = np.isin(phn, [PAU_ID, SIL_ID]) | ((phn == PAD_ID) & (d > 0))
    fr = float(getattr(cfg.data, "frame_rate", 50.0) or 50.0)
    min_sil_f = float(getattr(cfg.data, "min_silence_sec", 0.25)) * fr
    edge_f = float(getattr(cfg.data, "edge_silence_sec", 0.3)) * fr
    max_f = float(getattr(cfg.data, "segment_sec", 20.0) or 20.0) * fr
    spans = []
    cur_s = cur_e = None
    i = 0
    while i < n:
        if is_pause[i] and d[i] > 0:
            j = i
            while j + 1 < n and is_pause[j + 1] and d[j + 1] > 0:
                j += 1
            a0, b0 = float(starts[i]), float(ends[j])
            if b0 - a0 >= min_sil_f:
                if cur_s is not None:
                    spans.append((cur_s, cur_e))
                    cur_s = cur_e = None
            else:
                if cur_s is None:
                    cur_s = a0
                cur_e = b0
            i = j + 1
        else:
            if d[i] > 0:
                if cur_s is None:
                    cur_s = float(starts[i])
                cur_e = float(ends[i])
            i += 1
    if cur_s is not None:
        spans.append((cur_s, cur_e))
    if not spans:
        return []
    wins = []
    for k, (a0, b0) in enumerate(spans):
        left = max(0.0, a0 - edge_f)
        right = min(total_f, b0 + edge_f)
        if k > 0:
            prev_end = spans[k - 1][1]
            left = max(left, 0.5 * (prev_end + a0))
        if k + 1 < len(spans):
            next_start = spans[k + 1][0]
            right = min(right, 0.5 * (b0 + next_start))
        wins.append([left, right])
    merged = []
    for a0, b0 in wins:
        if merged and a0 <= merged[-1][1] + 1e-6 and (b0 - merged[-1][0]) <= max_f + 1e-6:
            merged[-1][1] = max(merged[-1][1], b0)
        else:
            merged.append([a0, b0])
    def _split_long(a0, b0):
        if b0 - a0 <= max_f + 1e-6:
            return [(a0, b0)]
        pause_c, edge_c = [], []
        for idx in range(n):
            if d[idx] <= 0:
                continue
            s0, s1 = float(starts[idx]), float(ends[idx])
            if a0 + 1e-6 < s0 < b0 - 1e-6:
                edge_c.append(s0)
            if is_pause[idx] and s0 >= a0 - 1e-6 and s1 <= b0 + 1e-6:
                # 只允许完全位于当前窗内部的静音段作为切点；边缘静音只作上下文，
                # 否则会在句首/句尾切出纯静音碎片（子代理审查 P1-3）。
                mid = 0.5 * (s0 + s1)
                if a0 + 1e-6 < mid < b0 - 1e-6:
                    pause_c.append(mid)
        pause_c = sorted(set(round(x, 4) for x in pause_c))
        edge_c = sorted(set(round(x, 4) for x in edge_c))
        res, cur = [], a0
        while b0 - cur > max_f + 1e-6:
            target = cur + max_f
            pick = None
            pc = [x for x in pause_c if cur + 1e-6 < x <= target + 1e-6]
            if pc:
                pick = max(pc)
            else:
                ec = [x for x in edge_c if cur + 1e-6 < x <= target + 1e-6]
                if ec:
                    pick = max(ec)
                else:
                    nxt = [x for x in (pause_c + edge_c) if x > cur + 1e-6]
                    if nxt:
                        pick = min(nxt)
            if pick is None or pick <= cur + 1e-6:
                pick = b0
            res.append((cur, pick))
            cur = pick
        if b0 - cur > 1e-6:
            res.append((cur, b0))
        return res
    out_f = []
    for a0, b0 in merged:
        out_f.extend(_split_long(float(a0), float(b0)))
    segs = []
    def _has_content(a0, b0):
        for idx in range(n):
            if d[idx] <= 0 or is_pause[idx]:
                continue
            if float(ends[idx]) > a0 + 1e-6 and float(starts[idx]) < b0 - 1e-6:
                return True
        return False
    for a0, b0 in out_f:
        s = max(0, int(round(a0 / fr * sr)))
        e = min(int(n_samples), int(round(b0 / fr * sr)))
        if e - s >= max(1, int(round(0.05 * sr))) and _has_content(a0, b0):
            segs.append((s, e - s))
    return segs


def slice_align_by_time(phn, dur_frames50, pitch, off_sample, win_samples, sr,
                        target_frames50):
    """审查 P1-1：把全曲 50Hz 帧对齐按时间窗裁剪并补零到 target_frames50。

    对齐工具对整曲产出 phn/dur（50Hz 帧）。分段后只保留与本窗相交的音素，
    首/尾音素按窗边界裁掉相交之外的时长；输出长度固定 = target_frames50。
    """
    off_f = off_sample * 50.0 / sr
    win_f = win_samples * 50.0 / sr
    out_phn, out_dur, out_pitch = [], [], []
    cursor = 0.0
    for p, d, pi in zip(phn, dur_frames50, pitch):
        d = float(d)
        a, b = cursor, cursor + max(d, 0.0)
        cursor = b
        if b <= off_f or a >= off_f + win_f or d <= 0 or len(out_phn) >= target_frames50:
            continue
        clipped = min(b, off_f + win_f) - max(a, off_f)
        if clipped <= 0:
            continue
        out_phn.append(int(p))
        out_dur.append(clipped)
        out_pitch.append(float(pi))
    return (np.asarray(out_phn, dtype=np.int64),
            np.asarray(out_dur, dtype=np.float32),
            np.asarray(out_pitch, dtype=np.float32))


def resample_wav(wav, orig_sr, target_sr):
    """[1,T] 波形重采样：torchaudio windowed-sinc（抗混叠），失败退回线性并告警。

    44.1k→24k 若用 F.interpolate(linear) 直接抽点，12 kHz 以上会折叠进带内，
    污染 mcep/bap 目标与声码器训练；因此必须走低通滤波的 sinc 重采样。
    """
    if orig_sr == target_sr:
        return wav
    x = wav.reshape(1, 1, -1)
    if _ta_resample is not None:
        try:
            return _ta_resample(x, orig_sr, target_sr,
                                resampling_method="sinc_interp_hann").reshape(1, -1)
        except Exception as exc:
            warnings.warn(f"[extract] torchaudio sinc 重采样失败({exc})；"
                          "改用线性插值（>12 kHz 混叠未滤除）")
    else:
        warnings.warn("[extract] 无 torchaudio，改用 scipy 多相滤波（抗混叠）")
    # 抗混叠回退：scipy.signal.resample_poly 是带 Kaiser 窗 FIR 的多相重采样，
    # 对 48k/44.1k -> 24k 有低通抑止，不会把 >12 kHz 折进带内（此前线性插值会）。
    try:
        from math import gcd as _gcd

        from scipy.signal import resample_poly as _rp
        _g = _gcd(int(orig_sr), int(target_sr))
        _up, _down = int(target_sr) // _g, int(orig_sr) // _g
        _y = _rp(np.asarray(x).reshape(-1).astype(np.float64), _up, _down)
        return torch.from_numpy(np.asarray(_y, dtype=np.float32)).reshape(1, -1)
    except Exception as exc:
        warnings.warn("[extract] scipy 多相重采样失败(%s)；退回线性插值（>12 kHz 混叠未滤除）" % exc)
    n = max(1, int(round(x.shape[-1] * target_sr / float(orig_sr))))
    return F.interpolate(x, size=n, mode="linear", align_corners=False).reshape(1, -1)


# ---------------------------------------------------------------------------
# WORLD 后端：统一走 svs.utils.world_backend（r3：优先 torchscriptworld，避免本机
# pyworld stub 返回全零/缺失 d4c；缺失时回退完整 pyworld）。输出均为 numpy。
# ---------------------------------------------------------------------------
from svs.utils.world_backend import get_world_backend as _world_backend  # noqa: E402


def extract_world_features(wav_np, sr, cfg, f0=None, frame_hop=120, frame_len=1024):
    """用 pyworld 提取 mcep+bap（审计标签，不进重建损失），200Hz / 5ms 帧移。

    - 关闭 mcep-based aperiodicity：code_aperiodicity 返回原生 aperiodicity indices。
    - fft_size=1024，hop=sr*0.005（24kHz 时 =120）。
    - 返回 (mcep[T, audit_mcep_dim], bap[T, audit_bap_dim], f0[T], t[T])：
      * f0=None（真实路径）：pw.dio + pw.stonemask 得到 F0 与同源 t，并一起送入
        cheaptrick/d4c，消除外部 F0 的帧中心错位与自相关八度错；
      * 传入 f0（合成/外部路径，如 autocorr_f0）：t 按帧中心
        (i*frame_hop + frame_len/2)/sr 计算；旧代码用 i*0.005，约偏 21 ms。
    - mcep/bap 维度走审计维度 audit_mcep_dim/audit_bap_dim（缺省回退到旧
      mcep_dim/bap_dim），与重建维度 feat_dim 解耦；pyworld 的 bap 原生带数
      被截断/补零到审计 bap 维度。
    """
    pw = _world_backend()
    wav64 = np.asarray(wav_np, dtype=np.float64).reshape(-1)
    if wav64.size < 256:
        n = cfg.data.max_frames * cfg.model.ds_factor
        wav64 = np.pad(wav64, (0, max(0, n - wav64.size)))
    if f0 is None or len(f0) == 0:
        _f0, t = pw.dio(wav64, sr, frame_period=5.0)
        f0 = pw.stonemask(wav64, _f0, t, sr)
    else:
        # 外部 F0 的帧中心在 i*frame_hop + frame_len/2，t 必须同源对齐
        f0 = np.asarray(f0, dtype=np.float64)
        t = (np.arange(len(f0)) * frame_hop + frame_len / 2.0) / float(sr)
    f0 = np.asarray(f0, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    sp = pw.cheaptrick(wav64, f0, t, sr, fft_size=1024)
    ap = pw.d4c(wav64, f0, t, sr, fft_size=1024)
    # 审计维度优先：mcep/bap 是控制反演输入，必须用 WORLD 原生 40/3 维语义，
    # 不受重建侧 feat_dim=80 / bap_dim=0 影响；老配置无 audit_* 时回退旧字段。
    audit_mcep_dim = int(getattr(cfg.model, "audit_mcep_dim", cfg.model.mcep_dim))
    audit_bap_dim = int(getattr(cfg.model, "audit_bap_dim", cfg.model.bap_dim))
    mcep = pw.code_spectral_envelope(sp, sr, audit_mcep_dim)                # [T, audit_mcep_dim]
    bap_full = pw.code_aperiodicity(ap, sr)                                # [T, n_bands]
    need = audit_bap_dim
    if bap_full.shape[-1] < need:
        bap = np.pad(bap_full, ((0, 0), (0, need - bap_full.shape[-1])))
    else:
        bap = bap_full[:, :need]
    return mcep.astype(np.float32), bap.astype(np.float32), f0.astype(np.float32), t


def add_control_fields(s, cfg, *, has_world=True):
    """反演 6 维控制曲线并写入特征 dict（未归一化）。

    - 真实模式：mcep/bap 已由 pyworld 按审计维度提取（has_world=True），voicing/phn 齐全。
    - 合成模式：用合成 mcep/bap/f0 反演，保证形状与字段一致供 smoke。
    审计 bap 恒为 audit_bap_dim（默认 3）维真实 WORLD 特征，气声控制直接取其
    浊音段均值，不再需要零维代理；亮度控制同样取自 40 维 mcep 的高阶带。
    写入 controls_raw[T50,6]->[6,T50]、bap_voiced_mean、f0_baseline、vib_residual_cents。
    """
    mcep = np.asarray(s["mcep"], dtype=np.float32)
    bap = np.asarray(s["bap"], dtype=np.float32)
    f0 = np.asarray(s["f0"], dtype=np.float32)
    voicing = np.asarray(s["voicing"], dtype=np.float32)
    phn = np.asarray(s.get("phn_id", np.array([], dtype=np.int64))).reshape(-1)
    # 批4a：控制反演仍需 50Hz 帧，统一经 duration helper 取帧（兼容 ms 落盘）。
    from svs.utils.duration import phn_dur_frames
    dur = phn_dur_frames(s, frame_rate=float(getattr(cfg.data, "frame_rate", 50.0)))
    inv = invert_controls(
        mcep, bap, f0, voicing,
        phn_id=phn if phn.size else None,
        phn_dur=dur if dur.size else None,
        ds_factor=int(cfg.model.ds_factor),
        frame_hop=int(cfg.audio.hop_length),
        sample_rate=int(cfg.audio.sample_rate),
    )
    s["controls_raw"] = inv["controls_raw"]
    s["bap_voiced_mean"] = inv["bap_voiced_mean"]
    s["f0_baseline"] = inv["f0_baseline"]
    s["vib_residual_cents"] = inv["vib_residual_cents"]
    return s


def autocorr_f0(wav, sr, frame_hop=120, frame_len=1024, fmin=60.0, fmax=800.0):
    n = max(0, (len(wav) - frame_len) // frame_hop + 1)
    f0 = np.zeros(n, dtype=np.float32)
    for i in range(n):
        seg = wav[i * frame_hop: i * frame_hop + frame_len].astype(np.float64)
        seg = seg - seg.mean()
        e = np.dot(seg, seg)
        if e < 1e-8:
            continue
        ac = np.correlate(seg, seg, mode="full")[frame_len - 1:]
        lo = max(2, int(sr / fmax))
        hi = min(frame_len - 1, int(sr / fmin))
        if hi <= lo:
            continue
        k = lo + int(np.argmax(ac[lo:hi + 1]))
        f0[i] = sr / k
    return f0


def downsample_mean(x, ds):
    """[T200] -> [T200//ds]，截断到 ds 的整数倍后分段均值。

    不能用裸 reshape：autocorr_f0 的帧数 (len-1024)//120+1 与 4 无整除关系，
    非整除时 reshape 会直接抛 ValueError。
    """
    x = np.asarray(x)
    n = len(x) // ds
    if n == 0:
        return x[:1] if len(x) else np.zeros(1, dtype=np.float32)
    return x[: n * ds].reshape(n, ds).mean(axis=1)


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__), __doc__)
    p.add_argument("--ssl-cmd", default=None, help="外部 SSL 提取器命令模板，含 {wav} {out}")
    p.add_argument("--no-ssl", action="store_true",
                   help="15h lyric-only 路线：不提取/不写 ssl_units/ssl_pooled（04 use_entry_adv=false 不读取）")
    p.add_argument("--align-cmd", default=None,
                   help="外部精标/高置信对齐命令模板，含 {wav} {out}；输出 npz 需含 phn_id/phn_dur/note_pitch")
    p.add_argument("--presegmented", action="store_true",
                   help="音频已按乐句预切分（如 GTSinger），整段不切；也可在 manifest 中逐条写 presegmented=1")
    args = p.parse_args()
    cfg = load_config(resolve_config_path(args.config), args.overrides)
    out = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "features"
    )
    feat_dir = os.path.join(out, "npz")
    os.makedirs(feat_dir, exist_ok=True)

    items = []
    n_empty_seg = 0  # 第八轮 F2：因对齐覆盖不足被跳过的空标签段计数
    if args.synthetic:
        rng = np.random.RandomState(cfg.train.seed)
        for i in range(args.n_items):
            s = synthesize_batch_numpy(cfg, rng, item=i)
            path = os.path.join(feat_dir, f"synth_{i:05d}.npz")
            s.update(
                {
                    "duration_hours": 0.005,
                    "clean_solo": 1,
                    "has_lyrics": 1,
                    "has_score": 1,
                    "separation_artifact": 0,
                }
            )
            add_control_fields(s, cfg)
            np.savez_compressed(path, **s)
            # 透传 audio_path：合成模式为 None，00b 读到后自然跳过（不伪造真实高频）
            # manifest 字段与真实路径对齐（TRAINING_PRE_TODO §1.1：每条含
            # feature_path/track_id/singer_id/valid_len/bucket/seg_duration_hours）。
            _vl = int(np.asarray(s["valid_len"]).reshape(-1)[0])
            _seg_samples = _vl * int(cfg.audio.hop_length) if "valid_len" in s else 0
            items.append({
                "feature_path": path, "id": f"synth_{i:05d}", "singer_id": int(s["spk_id"]),
                "audio_path": s.get("audio_path"),
                "track_id": os.path.abspath(path),  # 合成模式每条即独立曲目
                "seg_duration_hours": round(_seg_samples / float(cfg.audio.sample_rate) / 3600.0, 8),
                "valid_len": _vl,
                "duration_hours": s.get("duration_hours", 0.005),
                "clean_solo": s.get("clean_solo", 1),
                "has_lyrics": s.get("has_lyrics", 1),
                "has_score": s.get("has_score", 1),
                "separation_artifact": s.get("separation_artifact", 0),
                "bucket": str(s.get("bucket", "mid")),
            })
    else:
        if not args.manifest:
            p.error("真实模式需要 --manifest（音频清单）")
        with open(args.manifest, "r", encoding="utf-8") as fh:
            audio_items = [json.loads(l) for l in fh if l.strip()]
        if args.no_ssl and args.ssl_cmd:
            raise SystemExit("--no-ssl 与 --ssl-cmd 互斥；15h lyric-only 路线请只给 --no-ssl")
        if not args.ssl_cmd and not args.no_ssl:
            raise SystemExit(
                "SSL 单元必须由外部提取器缓存；请提供 --ssl-cmd 'python ssl_extract.py --wav {wav} --out {out}'"
                "，15h lyric-only 路线请显式加 --no-ssl（不写 ssl 字段）"
            )
        need_align_cmd = any(not it.get("align_path") for it in audio_items)
        if not args.align_cmd and need_align_cmd:
            raise SystemExit(
                "真实模式禁止用零填充伪造音素/乐谱/边界监督；请提供 --align-cmd 指向精标或高置信对齐工具，"
                "或在 manifest 每条提供预转换的 align_path（19_build_unified.py 产物）"
            )
        # 按歌手分组，参考 mel 从同人异句取。2026-12-19：选择逻辑抽到
        # svs.data.reference，审计/数据集与 01 提取共用同一真值，不再各写一份。
        ref_selections = build_reference_selection(audio_items)
        # 审查 P1-1/P1-2/P1-5：SSL/对齐仍对整曲跑一次，分段时按时间窗切片；
        # 参考 mel 取整句池化（不再只取前 80ms）；边界落 200Hz 平滑标签。
        ds = int(cfg.model.ds_factor)
        frame_rate = float(getattr(cfg.data, "frame_rate", 50.0))
        max_seg_sec = float(getattr(cfg.data, "max_segment_sec", 60.0) or 0.0)
        for i, it in enumerate(audio_items):
            wav, sr = sf.read(it["audio_path"], dtype="float32", always_2d=True)
            if wav.ndim == 2:
                wav = wav.mean(1)
            wav = torch.from_numpy(wav[None, :])
            if sr != cfg.audio.sample_rate:
                wav = resample_wav(wav, sr, cfg.audio.sample_rate)
                sr = cfg.audio.sample_rate
            wav_full = wav.squeeze(0).numpy().astype(np.float32)   # 整曲波形

            # 外部 SSL：整曲提一次，按段切片（不伪造单元）；15h lyric-only 可 --no-ssl 跳过
            if not args.no_ssl:
                ssl_out = os.path.join(feat_dir, f"ssl_{i:05d}.npy")
                rc = run_cmd_template(args.ssl_cmd, wav=it["audio_path"], out=ssl_out)
                if rc != 0 or not os.path.exists(ssl_out):
                    raise SystemExit(f"SSL 提取失败（退出码 {rc}）: {it['audio_path']}")
                ssl_units_full = np.load(ssl_out).astype(np.int64)
                pooled_path = ssl_out + ".pooled.npy"
                has_pooled = os.path.exists(pooled_path)
                ssl_pooled_full = (np.load(pooled_path).astype(np.float32) if has_pooled
                                   else None)
                if has_pooled and ssl_pooled_full.shape[0] != cfg.model.d_model:
                    raise SystemExit(f"SSL 池化特征维度应为 {cfg.model.d_model}，实际 {ssl_pooled_full.shape[0]}")
            else:
                ssl_units_full = None
                ssl_pooled_full = None
                has_pooled = False

            # 对齐/精标：整曲提一次，按段切片
            # 模板可用占位符：{wav} 音频、{out} 输出 npz、{label} 标注路径
            # （manifest 显式 label_path，或默认与音频同名的 .json，如 GTSinger 原始 JSON）。
            align_out = os.path.join(feat_dir, f"align_{i:05d}.npz")
            label_path = str(it.get("label_path") or
                             (os.path.splitext(str(it["audio_path"]))[0] + ".json"))
            if it.get("align_path"):
                # 统一转换器（scripts/19_build_unified.py）已落盘的 align npz，直接消费；
                # 不再重复调用外部对齐命令。
                align_src = str(it["align_path"])
                if not os.path.exists(align_src):
                    raise SystemExit(f"manifest align_path 不存在: {align_src}")
                align = dict(np.load(align_src, allow_pickle=False))
                src_desc = align_src
            else:
                rc = run_cmd_template(args.align_cmd, wav=it["audio_path"], out=align_out,
                                      label=label_path)
                if rc != 0 or not os.path.exists(align_out):
                    raise SystemExit(f"对齐/精标提取失败（退出码 {rc}）: {it['audio_path']}")
                align = dict(np.load(align_out, allow_pickle=False))
                src_desc = align_out
            for key in ("phn_id", "phn_dur", "note_pitch"):
                if key not in align:
                    raise SystemExit(f"对齐结果缺少 {key}: {src_desc}")
            phn_full = np.asarray(align["phn_id"], dtype=np.int64).reshape(-1)
            dur_full = np.asarray(align["phn_dur"], dtype=np.float32).reshape(-1)
            pitch_full = np.asarray(align["note_pitch"], dtype=np.float32).reshape(-1)
            # 第八轮 F13（P2）：外部 phone-map 可能产生超出词表的高 ID，
            # nn.Embedding 会越界崩溃（base 的 n_phonemes=64，id 必须 < 64）。
            # 统一在入口守卫，覆盖所有 --align-cmd 适配器。
            n_phn = int(getattr(cfg.data, "n_phonemes", 0))
            if n_phn > 0 and phn_full.size and int(phn_full.max()) >= n_phn:
                raise SystemExit(
                    f"[extract][phn-id] {it['audio_path']} 音素 ID 越界："
                    f"max={int(phn_full.max())} >= n_phonemes={n_phn}；"
                    f"请修正 phone-map 或提高 data.n_phonemes（避免 nn.Embedding 越界）")

            # 同人异句参考 mel：整句池化到 16 帧（P1-2）
            # 第七轮 Q5：pool 为空（单歌手/只有本曲）时旧实现静默用目标自身当参考，
            # 会让音色克隆退化为「复制目标」、zero-shot 评估虚高。这里显式告警并落
            # reference_is_target 标志，供审计/训练过滤；默认音色回退（问题16）尚未
            # 实现，故参考 mel 仍取自身以免 ref_mel 必填崩溃，但绝不静默。
            sel = ref_selections[i]
            reference_is_target = bool(sel["reference_is_target"])
            if reference_is_target:
                print(f"[extract][WARN] 歌手 {it.get('singer_id', 0)} 无同人异句参考，"
                      f"本条参考 mel 回退目标自身（reference_is_target=1）: {it['audio_path']}",
                      file=sys.stderr)
            ref_path = sel["reference_id"]
            ref_wav, rsr = sf.read(ref_path, dtype="float32", always_2d=True)
            if ref_wav.ndim == 2:
                ref_wav = ref_wav.mean(1)
            ref_wav = torch.from_numpy(ref_wav[None, :])
            if rsr != cfg.audio.sample_rate:
                ref_wav = resample_wav(ref_wav, rsr, cfg.audio.sample_rate)
            ref_mel_full = wav_to_mel(ref_wav, cfg)             # [1, n_mels, Tref]
            # P1-2：对整句做自适应池化，避免前 80ms 常是辅音/静音
            ref_mel = F.adaptive_avg_pool1d(ref_mel_full, 16).squeeze(0).numpy().astype(np.float32)

            _pv = it.get("presegmented", 0)
            _preseg_item = (_pv.strip().lower() in ("1", "true", "yes", "y")) if isinstance(_pv, str) else bool(_pv)
            presegmented = _preseg_item or bool(args.presegmented)
            if presegmented:
                segs = [(0, len(wav_full))]
            else:
                segs = phrase_segments_from_align(phn_full, dur_full, len(wav_full), sr, cfg)
            if not segs:
                n_empty_seg += 1
                print(f"[extract][empty-seg][WARN] 曲目 {i} 无有效非静音乐句（对齐全静音/空），跳过不落盘",
                      file=sys.stderr)
            for seg_k, (start, win) in enumerate(segs):
                # 每段按自身真实时长分配 T50/T200（不再全局固定 max_frames）；
                # 用 50Hz 帧整数倍下取整，保证 wav/acoustic/f0/align/valid_len 严格同栅格
                # （子代理审查 P1-1：ceil 会让非 20ms 整除段 valid_len 比 Tframes 少 2-3 帧）。
                win_n = int(min(int(win), max(0, len(wav_full) - int(start))))
                frame_span = ds * int(cfg.audio.hop_length)   # 50Hz 一帧对应采样数（24k/50Hz=480）
                if win_n < frame_span:
                    n_empty_seg += 1
                    continue
                T = win_n // frame_span
                if max_seg_sec > 0:
                    Tcap = max(1, int(round(max_seg_sec * frame_rate)))
                    if T > Tcap:
                        print(f"[extract][trunc][WARN] 段 {i}:{seg_k} 时长 {win_n/sr:.2f}s 超过 "
                              f"max_segment_sec={max_seg_sec}s，截断到 {Tcap/frame_rate:.2f}s",
                              file=sys.stderr)
                        T = Tcap
                Tframes = T * ds
                Taudio = Tframes * int(cfg.audio.hop_length)
                # win_n 对齐到 T*frame_span；与 Taudio 相等（24k/hop120/ds4），
                # 保证 seg_samples/manifest/align slice/valid_len 全部一致。
                win_n = min(win_n, Taudio)
                wav_for_world = wav_full[start:start + win_n].astype(np.float32)
                wav_seg = wav_for_world
                if len(wav_seg) < Taudio:
                    wav_seg = np.pad(wav_seg, (0, Taudio - len(wav_seg)))

                # 波形派生的声学目标：pyworld + VAE log-mel(dB)，都基于未补零段
                mcep, bap, f0_world, _t_pw = extract_world_features(wav_for_world, sr, cfg)
                acoustic = extract_vae_logmel(wav_for_world, sr, cfg)
                valid_len = Tframes   # 契约口径：所有特征统一 pad/trunc 到 Tframes
                f0 = f0_world[:Tframes]
                if len(f0) < Tframes:
                    f0 = np.pad(f0, (0, Tframes - len(f0)))
                voicing = (f0 > 0).astype(np.float32)
                seg_mel = wav_to_mel(torch.from_numpy(wav_seg[None]), cfg).squeeze(0).numpy()
                seg_mel = seg_mel[:, :len(f0)]
                if seg_mel.shape[-1] < len(f0):
                    seg_mel = np.pad(seg_mel, ((0, 0), (0, len(f0) - seg_mel.shape[-1])))

                # SSL 按段时间窗切片（--no-ssl 时整体跳过）
                if not args.no_ssl:
                    off_f = start * 50.0 / sr
                    off_i = int(round(off_f))
                    ssl_units = ssl_units_full[off_i:off_i + T]
                    if len(ssl_units) < T:
                        ssl_units = np.pad(ssl_units, (0, T - len(ssl_units)))
                    if has_pooled:
                        ssl_pooled = ssl_pooled_full[:, off_i:off_i + T]
                        if ssl_pooled.shape[-1] < T:
                            ssl_pooled = np.pad(ssl_pooled, ((0, 0), (0, T - ssl_pooled.shape[-1])))
                    else:
                        ssl_pooled = np.zeros((cfg.model.d_model, T), dtype=np.float32)
                else:
                    ssl_units = None
                    ssl_pooled = None

                # 对齐按段切片（P1-1）：全曲 50Hz 帧 -> 本窗 50Hz 帧
                phn, dur, pitch = slice_align_by_time(
                    phn_full, dur_full, pitch_full, start, win_n, sr, T)

                # 第八轮 F2（P0）：空标签段守卫。对齐未覆盖本窗时 slice_align_by_time 返回全 0：
                # 若落 npz，Step1 用全 0 SSL 预测真实 mel、Step2/3 用空谱面预测真实
                # mel，大量「空条件→真实音频」样本会主导训练（与 README「不用零
                # 填充伪造监督」直接矛盾）。这里显式跳过并计数，绝不落盘空条件样本。
                if (phn == 0).all() or float(dur.sum()) <= 0.0:
                    n_empty_seg += 1
                    print(f"[extract][empty-seg][WARN] 段 {i}:{seg_k} 起始 {start} "
                          f"无有效音素/dur（对齐覆盖不足），跳过不落盘", file=sys.stderr)
                    continue

                # 方案层#4：note 八度硬数据门。ROSVOT/对齐一旦把 note 判错一个八度，
                # delta=tanh*0.12 只能修 ±2 半音，数学上无法恢复，且 F0 辅助损失会
                # 被推到 10² 量级污染共享主干。逐音素比较 note 推导 F0 与 pyworld F0
                # 中位数，偏差>6 半音的音素占比超阈值则**屏蔽该分段**（不落 npz）。
                # 合成/对齐准确数据偏差≈0，不被误伤。
                d_cfg = getattr(cfg, "data", None)
                oct_max_semi = float(getattr(d_cfg, "note_octave_max_semitones", 6.0))
                oct_max_bad = float(getattr(d_cfg, "note_octave_max_bad_frac", 0.1))
                if oct_max_bad < 1.0:
                    from svs.utils.f0 import note_octave_audit
                    oct_audit = note_octave_audit(
                        pitch, dur, f0, ds_factor=ds, max_semitones=oct_max_semi)
                    if oct_audit["n_judged"] and oct_audit["bad_frac"] > oct_max_bad:
                        print(f"[extract][octave-gate] 屏蔽段 {i}:{seg_k} "
                              f"bad_frac={oct_audit['bad_frac']:.2f} "
                              f"({oct_audit['n_bad']}/{oct_audit['n_judged']}), "
                              f"worst={oct_audit['worst_semitones']:.1f}半音 > {oct_max_bad:.2f}")
                        continue

                # 边界：直接落 200Hz 平滑标签（P1-5），与 boundary_target_200 同口径；
                # 训练端 BCE 改用 score 平滑标签，npz 这份保留供 onset 权重/审计。
                # 审查 P3-2：旧 `.astype(int)` 向零截断，与训练端 boundary_target_200
                # 的 `round()` 差 1 帧。委托同一函数（单一真源），消除口径漂移。
                from svs.models.timing import boundary_target_200
                r = int(cfg.model.boundary_radius) * ds
                # 第七轮 Q2：传有效音素掩码（phn!=0 或 dur>0），排除右补零的句末伪边界。
                _dur200 = torch.as_tensor(dur * ds, dtype=torch.float32)[None]
                _valid = (torch.as_tensor(phn)[None] != 0) | (_dur200 > 0)
                _bd = boundary_target_200(_dur200, Tframes, radius=r, valid_mask=_valid)
                boundary = _bd[0].numpy().astype(np.float32)

                mcep = mcep.T; bap = bap.T                      # -> [dim, T]
                mcep = mcep[:, :Tframes]; bap = bap[:, :Tframes]
                if mcep.shape[-1] < Tframes:
                    mcep = np.pad(mcep, ((0, 0), (0, Tframes - mcep.shape[-1])))
                    bap = np.pad(bap, ((0, 0), (0, Tframes - bap.shape[-1])))
                acoustic = acoustic[:, :Tframes]
                if acoustic.shape[-1] < Tframes:
                    acoustic = np.pad(acoustic, ((0, 0), (0, Tframes - acoustic.shape[-1])))

                # 第七轮 Q4/Q8：本段实际有效样本数（末尾窗可能不足 win_n）。先算好，
                # npz 的 start_sample/seg_samples 与 manifest 的 seg_duration_hours 共用。
                seg_samples = min(int(win_n), max(0, len(wav_full) - int(start)))
                s = {
                    "acoustic": acoustic,
                    "mcep": mcep.astype(np.float32),
                    "bap": bap.astype(np.float32),
                    "mel": seg_mel.astype(np.float32),
                    "f0": f0.astype(np.float32),
                    "voicing": voicing.astype(np.float32),
                    "f0_50": downsample_mean(f0, cfg.model.ds_factor).astype(np.float32),
                    "voicing_50": downsample_mean(voicing, cfg.model.ds_factor).astype(np.float32),
                    "phn_id": phn,
                    "phn_dur": frames_to_ms(dur),
                    "dur_unit": "ms",
                    "note_pitch": pitch,
                    "ref_mel": ref_mel,
                    # 第七轮 Q5：标记参考是否退化为目标自身（审计/zero-shot 过滤用）。
                    "reference_is_target": np.array(int(reference_is_target), dtype=np.int64),
                    "boundary": boundary,
                    "reliable": (np.ones(T, dtype=np.float32) if has_pooled else np.zeros(T, dtype=np.float32)),
                    "wav": wav_seg,
                    # 第七轮 Q8：分段起点/长度（24k 重采样域）。00b 据此从同源同段截取
                    # 48k 监督，避免长曲非首段的 wav_48k 从曲首截取而与 24k wav 错位。
                    "start_sample": np.array(int(start), dtype=np.int64),
                    "seg_samples": np.array(int(seg_samples), dtype=np.int64),
                    "valid_len": np.array(valid_len, dtype=np.int64),
                    "spk_id": np.array(it.get("singer_id", 0), dtype=np.int64),
                    # 第七轮 Q3：bucket 等审计元数据写入 npz（此前只在 manifest，
                    # 00_audit 真实模式读 npz 恒得 "mid"，high_fast 门禁永远为 0）。
                    "bucket": str(it.get("bucket", "mid")),
                    "duration_hours": float(it.get("duration_hours", 0.005)),
                    "clean_solo": int(it.get("clean_solo", 1)),
                    "has_lyrics": int(it.get("has_lyrics", 0)),
                    "has_score": int(it.get("has_score", 0)),
                    "separation_artifact": int(it.get("separation_artifact", 0)),
                }
                if not args.no_ssl:
                    s["ssl_units"] = ssl_units
                    s["ssl_pooled"] = ssl_pooled
                add_control_fields(s, cfg)
                seg_id = f"item_{i:05d}" if len(segs) == 1 else f"item_{i:05d}_s{seg_k:03d}"
                path = os.path.join(feat_dir, f"{seg_id}.npz")
                np.savez_compressed(path, **s)
                # 第七轮 Q4：本段【实际有效】时长。曲目级 duration_hours 仍保留在
                # manifest 供审计按 track_id 去重，避免长曲切 N 段后整曲小时数被重复
                # 累计 N 次（重叠回退窗还会再多算一次）。seg_samples 已在 s dict 前算好。
                seg_duration_hours = seg_samples / float(sr) / 3600.0
                items.append({
                    "feature_path": path, "id": seg_id, "singer_id": it.get("singer_id", 0),
                    "audio_path": it.get("audio_path"),
                    "track_id": (str(it["track_id"]) if it.get("track_id")
                                 else os.path.abspath(str(it.get("audio_path", "")))),  # 曲目级去重键（如 singer|song）
                    "source": str(it.get("source", "") or ""),
                    "seg_duration_hours": round(seg_duration_hours, 8),
                    # 审查 P2-4：分桶/切分需要的帧数元数据直接落 manifest，
                    # 让 LengthBucketSampler 只读 JSONL、不逐项 np.load 整段特征。
                    "valid_len": int(valid_len),
                    "duration_hours": float(it.get("duration_hours", 0.005)),
                    "clean_solo": int(it.get("clean_solo", 1)),
                    "has_lyrics": int(it.get("has_lyrics", 0)),
                    "has_score": int(it.get("has_score", 0)),
                    "separation_artifact": int(it.get("separation_artifact", 0)),
                    "bucket": it.get("bucket", "mid"),
                })

    manifest_path = os.path.join(out, "manifest.jsonl")
    write_manifest(manifest_path, items)

    # 控制量（清单第 1 步）：全库拟合 1%-99% 百分位归一化，训练/推理同量纲。
    # 先收集所有 controls_raw，再逐条写回归一化 controls[T50,6]（原始值保留供审计）。
    raw_curves, valid_lens = [], []
    for it in items:
        with np.load(it["feature_path"], allow_pickle=False) as z:
            if "controls_raw" in z:
                raw_curves.append(np.asarray(z["controls_raw"], dtype=np.float64))
                # 200Hz valid_len -> 50Hz 有效帧（向下取整，排除尾部补零的半帧）
                valid_lens.append(int(z["valid_len"]) // cfg.model.ds_factor)
    ctrl_norm = fit_control_normalizer(raw_curves, valid_lens=valid_lens)
    for it in items:
        with np.load(it["feature_path"], allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        if "controls_raw" in d:
            d["controls"] = apply_control_normalizer(d["controls_raw"], ctrl_norm)
            np.savez_compressed(it["feature_path"], **d)
    print(f"[extract] 控制量归一化: p01={[round(v,3) for v in ctrl_norm['controls_p01']]} "
          f"p99={[round(v,3) for v in ctrl_norm['controls_p99']]}")

    # 目标域统计量：mcep/bap 是 WORLD 审计标签（按 audit_mcep_dim/audit_bap_dim 逐维记录），
    # acoustic 是 80维 log-mel(dB) 重建目标；审计统计量不进重建损失。
    m_stats, b_stats, a_stats, n = [], [], [], 0
    for it in items:
        with np.load(it["feature_path"], allow_pickle=False) as z:
            if "mcep" in z and "bap" in z:
                m_stats.append(np.asarray(z["mcep"], dtype=np.float64))
                b_stats.append(np.asarray(z["bap"], dtype=np.float64))
                n += 1
            if "acoustic" in z:
                a_stats.append(np.asarray(z["acoustic"], dtype=np.float64))
    if a_stats:
        # npz 中 acoustic 为 [80, T]；转置成 [T, 80] 后按维统计 dB 均值/方差
        a_all = np.concatenate([a.T.reshape(-1, a.shape[0]) for a in a_stats], axis=0)
        acoustic_mean, acoustic_std = a_all.mean(0).tolist(), a_all.std(0).clip(1e-3).tolist()
    else:
        acoustic_mean, acoustic_std = -50.0, 13.0
    if n:
        # npz 中 mcep/bap 为 [dim, T]；转置成 [T, dim] 后按维统计，得到 per-dim mean/var
        m_all = np.concatenate([m.T.reshape(-1, m.shape[0]) for m in m_stats], axis=0)
        # 审计 bap 默认 3 维，按审计维度逐维统计；仅老 npz（bap 为空）留空列表
        if b_stats and b_stats[0].shape[0] > 0:
            b_all = np.concatenate([b.T.reshape(-1, b.shape[0]) for b in b_stats], axis=0)
            bap_mean, bap_std = b_all.mean(0).tolist(), b_all.std(0).clip(1e-3).tolist()
        else:
            bap_mean, bap_std = [], []
        stats = {
            "mcep_mean": m_all.mean(0).tolist(), "mcep_std": m_all.std(0).clip(1e-3).tolist(),
            "bap_mean": bap_mean, "bap_std": bap_std,
            "acoustic_mean": acoustic_mean, "acoustic_std": acoustic_std,
            "num_items": n,
            "note": "目标域统计量；mcep/bap 仅审计标签，acoustic 为 80维 log-mel(dB) 重建目标",
        }
    else:
        stats = {"mcep_mean": 0.0, "mcep_std": 1.0, "bap_mean": 0.0, "bap_std": 1.0,
                 "acoustic_mean": acoustic_mean, "acoustic_std": acoustic_std, "num_items": 0}
    # 控制量归一化参数落盘（训练/推理共用）
    stats.update(ctrl_norm)
    with open(os.path.join(out, "stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    if not args.synthetic and n_empty_seg:
        print(f"[extract][WARN] 共跳过 {n_empty_seg} 个空标签段（对齐覆盖不足，见上文 empty-seg 告警）；"
              f"建议用逐段对齐（--align-cmd 支持 {{start}}/{{duration}}）或补齐标注，"
              f"否则有效段占比过低会削弱训练", file=sys.stderr)
    print(f"[extract] 写出 {len(items)} 条特征 -> {manifest_path}；统计量 -> {os.path.join(out, 'stats.json')}"
          + (f"；空标签段跳过 {n_empty_seg}" if n_empty_seg else ""))


if __name__ == "__main__":
    main()
