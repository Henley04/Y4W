#!/usr/bin/env python3
"""真实数据适配器：把 ModelScope 日语歌声的音素标注/音频接到 01_extract_features。

用法（作为 --align-cmd / --ssl-cmd 的目标脚本）：
  # 对齐：把 label/<utt>.json 转成 01 期望的 npz
  python scripts/real_data_adapters.py align --wav /path/<utt>.wav --out /path/align.npy \
      --label-dir /path/label --phone-map /path/phone_map.csv --max-frames 256 --sr 24000

  # SSL 单元：从真实 wav 派生确定性离散单元 + 池化表征（占位，生产需换 HuBERT）
  python scripts/real_data_adapters.py ssl --wav /path/<utt>.wav --out /path/ssl.npy \
      --sr 24000 --max-frames 256 --d-model 192 --codebook 512

重要声明：
- 音素边界、时长、MIDI 音高全部来自数据集的真实 STARS 标注，不是伪造。
- SSL 单元是占位提取器（mel→码本量化），仅用于验证数据流；真实训练必须
  替换为 HuBERT / HuBERT-日语 等内容单元的离线缓存，否则歌词入口桥接无真实语义。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np
import soundfile as sf


def _load_phone_map(path):
    """source_phone(jp_phone) -> int id。

    专家建议 2026-12-16：PAD=0 保留给无效填充，有效静音与特殊事件使用独立 ID
    （SIL=1, PAU=2, BR=3, CL=4, N=5），普通音素从 6 起分配；不再把 pau 写成 0。
    """
    from svs.data.phone_vocab import FIRST_FREE_ID, RESERVED_TOKENS

    pm = dict(RESERVED_TOKENS)
    next_id = FIRST_FREE_ID
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                jp = (row.get("jp_phone") or "").strip()
                if jp and jp not in pm:
                    pm[jp] = next_id
                    next_id += 1
    return pm


def align(wav_path, out_path, label_dir, phone_map, max_frames, sr, frame_rate=50):
    """把 word JSON 转成 01_extract_features 期望的 align npz。

    2026-12-16 统一改造（DATA_FORMAT.md §Layer B）：
    - 复用 `svs.data.align_convert`：自动识别 GTSinger 绝对时间 / STARS 相对时间；
      逐音素 MIDI 由音符区间与音素区间最大重叠分配；统一词表 config/phone_map_ja.json；
    - **不再把对齐截断到前 max_frames 帧**：01 需要整曲对齐再按时间窗切片（旧实现
      对 >5.12s 的歌曲只输出前 5.12s，后续段会变成空标签被守卫跳过）。
    - 输出 phn_dur 单位=50Hz 帧（秒×50，可小数），与 01 slice_align_by_time 契约一致。
    """
    from svs.data.align_convert import words_to_arrays, ALIGN_FPS
    import soundfile as _sf
    from svs.data.phone_map import load_phone_map

    utt = os.path.splitext(os.path.basename(wav_path))[0]
    label_path = os.path.join(label_dir, utt + ".json")
    if not os.path.exists(label_path):
        raise SystemExit(f"[align] 缺少标注 {label_path}")
    words = json.load(open(label_path, "r", encoding="utf-8"))
    info = _sf.info(wav_path)
    dur_sec = info.frames / float(info.samplerate)
    ids, dur_f50, pitch, warns = words_to_arrays(
        words, load_phone_map(), dur_sec=dur_sec, time_base="auto")
    out = out_path if out_path.endswith(".npz") else out_path + ".npz"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, phn_id=ids.astype(np.int64), phn_dur=dur_f50.astype(np.float32),
             note_pitch=pitch.astype(np.float32),
             note_source=np.array("score"))
    for w in warns[:5]:
        print(f"[align][warn] {utt}: {w}")
    print(f"[align] {utt}: L={len(ids)} total={dur_f50.sum()/ALIGN_FPS:.2f}s "
          f"voiced={(pitch>0).sum()}/{len(pitch)} -> {out}")

def ssl(wav_path, out_path, sr, max_frames, d_model, codebook, frame_rate=50):
    """占位 SSL 单元：从真实 wav 的 mel 做确定性码本量化，输出 (max_frames,) int64 单元
    以及可选 {out}.pooled.npy = (d_model, max_frames) 池化表征。生产必须替换为真实 SSL。
    """
    wav, wsr = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(1)
    # 重采样到目标 sr
    if wsr != sr:
        n = int(len(wav) * sr / wsr)
        wav = np.interp(np.linspace(0, len(wav), n, endpoint=False), np.arange(len(wav)), wav).astype(np.float32)
    hop = sr // frame_rate  # 50Hz 单元帧率，与主干一致
    T = max_frames
    need = T * hop
    if len(wav) < need:
        wav = np.pad(wav, (0, need - len(wav)))
    # 简化的 mel-like 滤波器组能量（确定性，无需外部模型）
    n_fft, n_bands = 1024, 40
    frame = np.arange(n_fft) - n_fft // 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mel_min, mel_max = 20.0 * math.log1p(20.0 / 700.0), 20.0 * math.log1p((sr / 2) / 700.0)
    mel_pts = np.linspace(mel_min, mel_max, n_bands + 2)
    hz_pts = 700.0 * (np.expm1(mel_pts / 20.0))
    fb = np.zeros((n_bands, len(freqs)), dtype=np.float32)
    for i in range(n_bands):
        lo, mid, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        band = (freqs >= lo) & (freqs <= hi)
        fb[i, band] = np.maximum(0.0, np.minimum((freqs[band] - lo) / max(1e-6, mid - lo),
                                                  (hi - freqs[band]) / max(1e-6, hi - mid)))
    units = np.zeros(T, dtype=np.int64)
    pooled = np.zeros((d_model, T), dtype=np.float32)
    rng = np.random.RandomState(0)  # 固定码本，保证可复现
    codebook = rng.randn(codebook, n_bands).astype(np.float32)
    for t in range(T):
        seg = wav[t * hop: t * hop + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        spec = np.abs(np.fft.rfft(seg * np.hanning(n_fft)))
        feat = np.log1p(fb @ spec).astype(np.float32)
        units[t] = int(np.argmin(((codebook - feat) ** 2).sum(1))) + 1
        # 池化表征：把 40 维 mel 投影/循环填充到 d_model，作为歌词入口 SSL 辅助监督占位
        if d_model <= n_bands:
            pooled[:, t] = feat[:d_model]
        else:
            pooled[:, t] = np.resize(feat, d_model)
    np.save(out_path, units[:T])
    np.save(out_path + ".pooled.npy", pooled[:, :T])
    print(f"[ssl] {os.path.basename(wav_path)}: units={units.shape}, pooled={pooled.shape}（占位提取器）")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pa = sub.add_parser("align")
    pa.add_argument("--wav", required=True); pa.add_argument("--out", required=True)
    pa.add_argument("--label-dir", required=True); pa.add_argument("--phone-map", default=None)
    pa.add_argument("--max-frames", type=int, default=256); pa.add_argument("--sr", type=int, default=24000)
    pa.add_argument("--frame-rate", type=int, default=50)
    ps = sub.add_parser("ssl")
    ps.add_argument("--wav", required=True); ps.add_argument("--out", required=True)
    ps.add_argument("--sr", type=int, default=24000); ps.add_argument("--max-frames", type=int, default=256)
    ps.add_argument("--d-model", type=int, default=192); ps.add_argument("--codebook", type=int, default=512)
    ps.add_argument("--frame-rate", type=int, default=50)
    a = p.parse_args()
    if a.cmd == "align":
        align(a.wav, a.out, a.label_dir, a.phone_map, a.max_frames, a.sr, a.frame_rate)
    else:
        ssl(a.wav, a.out, a.sr, a.max_frames, a.d_model, a.codebook, a.frame_rate)


if __name__ == "__main__":
    main()
