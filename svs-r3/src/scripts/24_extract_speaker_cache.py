#!/usr/bin/env python3
"""从特征 manifest 预提取冻结身份编码器原始 embedding 缓存（方案 §27 / Phase 2）。

每条参考片段：
    16k 单声道波形（feature npz 的 ``wav`` 优先，其次 ``wav_path`` / ``audio_path``）
    → 4 s 最高能量窗（2 s 步幅，选 1 段；超过 min_input_sec 的短参考整段使用）
    → 16 kHz Kaldi FBank80（dither=0、逐频带减均值）
    → 冻结 ERes2NetV2 → L2 归一化 192 维 FP32 原始 embedding。

缓存目录写 metadata.json / embeddings.npy / index.jsonl / quality.jsonl；metadata
记录 backend/revision/weight_sha256/frontend_version，供训练期指纹硬校验。
质量字段只写真实可测量量（rms/duration），未接入可信 SNR/多人检测器前不伪造，
``status=UNKNOWN``、``quality_score=null``（聚合按等权处理）。

用法：
  python scripts/24_extract_speaker_cache.py \
      --backend eres2netv2 --manifest outputs/speaker_data/train.jsonl \
      --device cpu --output outputs/speaker_cache/eres2netv2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from svs.config import load_config, resolve_config_path  # noqa: E402
from svs.data.reference import track_keys  # noqa: E402
from svs.speaker.backend import BACKEND_SPECS, load_encoder_from_cfg  # noqa: E402
from svs.speaker.cache import build_cache_metadata, write_cache  # noqa: E402
from svs.speaker.config import (  # noqa: E402
    FRONTEND_VERSION, resolve_repo_path, sha256_file, validate_speaker_config,
)
from svs.speaker.enrollment import select_reference_chunks  # noqa: E402
from svs.speaker.frontend import resample_reference  # noqa: E402

SR16 = 16000


def _read_jsonl(path):
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load_waveform_16k(row: dict, cfg, channel: int = 0) -> np.ndarray:
    """按优先级解析参考片段波形并重采样到 16 kHz。"""
    from svs.speaker.frontend import load_reference_16k, load_mono

    wav_path = row.get("wav_path")
    if wav_path and os.path.isfile(str(wav_path)):
        return load_reference_16k(str(wav_path), channel=channel).numpy().astype(np.float32)

    feature_path = row.get("feature_path")
    if feature_path and os.path.isfile(str(feature_path)):
        d = np.load(str(feature_path), allow_pickle=False)
        if "wav" in d.files:
            w = np.asarray(d["wav"], dtype=np.float32).reshape(-1)
            src_sr = int(row.get("sample_rate") or getattr(cfg.audio, "sample_rate", 24000))
            return resample_reference(w, src_sr, SR16)

    audio_path = row.get("audio_path")
    if audio_path and os.path.isfile(str(audio_path)):
        x, sr = load_mono(str(audio_path), channel=channel)
        start = row.get("audio_start_sec")
        end = row.get("audio_end_sec")
        if start is not None:
            a = max(0, int(round(float(start) * sr)))
            b = int(round(float(end) * sr)) if end is not None else len(x)
            x = x[a:b]
        return resample_reference(x, sr, SR16)

    if audio_path:
        raise FileNotFoundError(f"[24][FATAL] 找不到音频来源: {audio_path}")
    raise ValueError(f"[24][FATAL] manifest 行缺少可用参考音频字段（wav_path/feature_path/audio_path）: {row}")


def _best_chunk_16k(wav16: np.ndarray, chunk_sec: float, stride_sec: float,
                    min_input_sec: float = 1.0) -> tuple[np.ndarray, float, float]:
    """选最高能量窗；返回 (chunk_wave, start_sec, end_sec)。"""
    wav = np.asarray(wav16, dtype=np.float32).reshape(-1)
    if not np.isfinite(wav).all():
        raise ValueError("[24][FATAL] 参考波形含 NaN/Inf")
    dur = len(wav) / float(SR16)
    if dur < float(min_input_sec):
        raise ValueError(f"[24][FATAL] 参考短于 {min_input_sec}s（{dur:.3f}s）")
    chunks = select_reference_chunks(
        torch.from_numpy(wav),
        enrollment={"min_input_sec": min_input_sec, "target_chunk_sec": chunk_sec,
                    "candidate_stride_sec": stride_sec, "max_selected_chunks": 1,
                    "allow_overlap_selected": False},
    )
    s, e = chunks[0]
    return wav[s:e], s / float(SR16), e / float(SR16)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", default="eres2netv2")
    p.add_argument("--manifest", required=True, help="参考片段 manifest JSONL")
    p.add_argument("--config", default="15h", help="用于读取 speaker 配置/权重 lock 的配置名或路径")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", default=None, help="缓存目录（缺省 cfg.speaker.cache.cache_dir）")
    p.add_argument("--chunk-sec", type=float, default=4.0)
    p.add_argument("--stride-sec", type=float, default=2.0)
    p.add_argument("--max-per-track", type=int, default=0,
                   help=">0 时每个规范曲目按 RMS 仅保留前 N 条片段（控制缓存规模）")
    p.add_argument("--limit", type=int, default=0, help=">0 仅处理前 N 行（调试）")
    p.add_argument("--allow-skip-invalid", action="store_true",
                   help="显式允许跳过非法片段并计数（默认非法即失败，避免错误静默进入缓存）")
    args = p.parse_args()

    cfg = load_config(resolve_config_path(args.config))
    spk = validate_speaker_config(cfg)
    backend = str(args.backend or spk.backend).strip().lower()
    if backend not in BACKEND_SPECS:
        raise SystemExit(f"[24][FATAL] 未知 backend={backend!r}")
    cfg.speaker.backend = backend
    cfg.speaker.model.architecture = BACKEND_SPECS[backend]["architecture"]

    enc = load_encoder_from_cfg(cfg, device=args.device, verify=True)
    weight_sha = sha256_file(resolve_repo_path(spk.model.checkpoint))

    rows_in = _read_jsonl(args.manifest)
    if args.limit > 0:
        rows_in = rows_in[: int(args.limit)]

    emb_list, index_rows, quality_rows = [], [], []
    skipped = []
    per_track = {}
    for i, row in enumerate(rows_in):
        try:
            wav16 = _load_waveform_16k(row, cfg, channel=int(spk.frontend.mono_channel))
            chunk, s_sec, e_sec = _best_chunk_16k(
                wav16, float(args.chunk_sec), float(args.stride_sec),
                float(spk.enrollment.min_input_sec))
            if not np.isfinite(chunk).all() or float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2))) < 1e-5:
                raise ValueError("参考片段近似静音")
            t = torch.from_numpy(np.ascontiguousarray(chunk))
            with torch.no_grad():
                emb = enc.encode_16k(t).reshape(-1).detach().cpu().numpy().astype(np.float32)
            if emb.shape != (192,) or not np.isfinite(emb).all():
                raise ValueError(f"embedding 异常: {emb.shape}")
        except Exception as exc:
            if args.allow_skip_invalid:
                skipped.append({"manifest_index": i, "id": row.get("id"), "reason": str(exc)})
                continue
            raise SystemExit(f"[24][FATAL] manifest 第 {i} 行处理失败: {exc}") from exc

        rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
        tkeys = sorted(track_keys(row, idx=i))
        tkey = tkeys[0] if tkeys else f"__row_{i}"
        # audio_content_hash：基于实际参与编码的 16k 片段内容（识别同内容重复片段）
        content_hash = hashlib.sha256(chunk.astype("<f4").tobytes()).hexdigest()
        meta_row = {
            "row": len(index_rows),
            "reference_id": str(row.get("reference_id") or row.get("id") or row.get("audio_path")
                                or row.get("track_id") or f"__row_{i}"),
            "id": row.get("id"),
            "singer_id": str(row.get("singer_id", row.get("spk_id", ""))),
            "track_id": row.get("track_id"),
            "canonical_track_id": row.get("canonical_track_id"),
            "source_track_id": row.get("source_track_id"),
            "audio_path": row.get("audio_path"),
            "feature_path": row.get("feature_path"),
            "audio_content_hash": content_hash,
            "segment_start": round(float(s_sec), 4),
            "segment_end": round(float(e_sec), 4),
            "encoder_weight_sha256": weight_sha,
            "frontend_version": FRONTEND_VERSION,
        }
        q_row = {
            "row": len(index_rows),
            "chunk_duration_sec": round(float(e_sec - s_sec), 4),
            "rms": rms,
            "quality_score": None,
            "status": "UNKNOWN",
        }
        emb_list.append(emb)
        index_rows.append(meta_row)
        quality_rows.append(q_row)
        per_track.setdefault(tkey, []).append(len(emb_list) - 1)
        if (i + 1) % 200 == 0:
            print(f"[24] 已处理 {i + 1}/{len(rows_in)} 行，缓存 {len(emb_list)} 条")

    if args.max_per_track and args.max_per_track > 0:
        keep = set()
        for tkey, row_ids in per_track.items():
            ranked = sorted(row_ids, key=lambda r: -float(quality_rows[r]["rms"]))[: int(args.max_per_track)]
            keep.update(ranked)
        old_to_new = {old: new for new, old in enumerate(sorted(keep))}
        emb_arr = np.stack([emb_list[o] for o in sorted(keep)], axis=0) if keep else np.zeros((0, 192), np.float32)
        new_index, new_quality = [], []
        for old in sorted(keep):
            mr = dict(index_rows[old]); mr["row"] = old_to_new[old]
            qr = dict(quality_rows[old]); qr["row"] = old_to_new[old]
            new_index.append(mr); new_quality.append(qr)
        index_rows, quality_rows = new_index, new_quality
    else:
        emb_arr = np.stack(emb_list, axis=0) if emb_list else np.zeros((0, 192), np.float32)

    if len(index_rows) == 0:
        raise SystemExit("[24][FATAL] 没有成功提取任何参考片段")

    out_dir = args.output or spk.cache.cache_dir
    meta = build_cache_metadata(cfg, segment_sec=float(args.chunk_sec), extra={
        "source_manifest": os.path.abspath(args.manifest),
        "num_rows": len(index_rows),
        "skipped_invalid": len(skipped),
    })
    cache = write_cache(out_dir, meta, index_rows, emb_arr, quality_rows)
    summary = {
        "output": cache.cache_dir,
        "backend": backend,
        "weight_sha256": weight_sha,
        "rows": cache.num_rows,
        "skipped_invalid": len(skipped),
        "singers": len({r["singer_id"] for r in index_rows}),
        "chunk_sec": float(args.chunk_sec),
        "frontend_version": FRONTEND_VERSION,
    }
    print("[24] 完成: " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
