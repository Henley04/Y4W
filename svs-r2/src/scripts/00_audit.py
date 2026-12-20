#!/usr/bin/env python3
"""Step 0：数据审计。先审计、再定规模；统计四格分布与可用性，不训练模型。"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

from scripts_common import add_common_args
from svs.config import load_config, resolve_config_path
from svs.data.dataset import SVSDataset


def audit_manifest(items, synthetic=False, dedup_tracks=False):
    """统计四格分布与可用小时数。

    dedup_tracks=True（真实 manifest）：长曲切成 N 段后，每段原样复制整曲
    duration_hours 与 bucket，逐段累加会把小时数放大约 N 倍（第七轮审查 Q4）。
    按 track_id 去重——每曲只计一次整曲时长与曲目级标签。
    """
    if dedup_tracks:
        seen, dedup = set(), []
        for it in items:
            tid = it.get("track_id") or it.get("audio_path") or it.get("id")
            if tid in seen:
                continue
            seen.add(tid)
            dedup.append(it)
        items = dedup
    buckets = {"mid": 0.0, "high": 0.0, "fast": 0.0, "high_fast": 0.0}
    total = 0.0
    clean = 0.0
    lyric = 0.0
    artifact = 0.0
    score = 0.0
    for it in items:
        dur = float(it.get("duration_hours", 0.0))
        total += dur
        bucket = it.get("bucket", "mid")
        buckets[bucket] = buckets.get(bucket, 0.0) + dur
        clean += dur if bool(it.get("clean_solo", True)) else 0.0
        lyric += dur if bool(it.get("has_lyrics", True)) else 0.0
        score += dur if bool(it.get("has_score", False)) else 0.0
        artifact += dur if bool(it.get("separation_artifact", False)) else 0.0
    cross = buckets.get("high_fast", 0.0) / max(total, 1e-8)
    return {
        "note": "合成占位统计，仅验证脚本流程" if synthetic else "真实 manifest 统计",
        "total_hours": round(total, 3),
        "buckets": {k: round(v, 3) for k, v in buckets.items()},
        "clean_solo_ratio": round(clean / max(total, 1e-8), 4),
        "has_lyrics_ratio": round(lyric / max(total, 1e-8), 4),
        "has_score_ratio": round(score / max(total, 1e-8), 4),
        "separation_artifact_ratio": round(artifact / max(total, 1e-8), 4),
        "high_fast_ratio": round(cross, 4),
        "cross_grid_ok": cross >= 0.03,
        "cross_grid_recommended_band": [0.03, 0.05],
        "action": (
            "足量，可进入 Step1" if cross >= 0.05
            else ("临界（3–5%）：进入 Step1 但需自录/受控变换兜底" if cross >= 0.03
                  else "交叉格子不足：优先自录补录/受控变换，不用半监督硬撑")
        ),
    }


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__), __doc__)
    args = p.parse_args()
    cfg = load_config(resolve_config_path(args.config))
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "audit")
    os.makedirs(out, exist_ok=True)

    if args.synthetic:
        ds = SVSDataset(cfg=cfg, synthetic=True, n_items=args.n_items)
        items = []
        rng = np.random.RandomState(cfg.train.seed)
        for i, sample in enumerate(ds.items):
            items.append(
                {
                    "id": f"synth_{i:05d}",
                    "duration_hours": 0.005,
                    "bucket": sample["bucket"],
                    "clean_solo": rng.rand() > 0.15,
                    "has_lyrics": rng.rand() > 0.25,
                    "has_score": rng.rand() > 0.6,
                    "separation_artifact": rng.rand() < 0.12,
                }
            )
        report = audit_manifest(items, synthetic=True)
    else:
        if not args.manifest:
            p.error("真实模式需要 --manifest")
        ds = SVSDataset(manifest=args.manifest, cfg=cfg)
        items = []
        missing_bucket = 0
        for i in range(len(ds)):
            mitem = ds.items[i]
            path = mitem["feature_path"]
            # 第七轮 Q3：bucket/时长等审计元数据以 manifest 为单一真源。
            # 老 manifest/npz 可能没有 bucket：显式计数告警，不静默当 "mid"
            # （否则 high_fast 交叉格永远为 0，Step0 决策被扭曲）。
            has_meta = any(k in mitem for k in ("bucket", "duration_hours",
                                                "clean_solo", "has_score"))
            if has_meta:
                bucket = mitem.get("bucket", None)
                if bucket is None:
                    missing_bucket += 1
                    bucket = "mid"
                items.append(
                    {
                        "id": mitem.get("id", os.path.basename(path)),
                        "track_id": mitem.get("track_id") or mitem.get("audio_path") or os.path.basename(path),
                        "duration_hours": float(mitem.get("duration_hours", 0.005)),
                        "bucket": str(bucket),
                        "clean_solo": bool(mitem.get("clean_solo", 1)),
                        "has_lyrics": bool(mitem.get("has_lyrics", 1)),
                        "has_score": bool(mitem.get("has_score", 0)),
                        "separation_artifact": bool(mitem.get("separation_artifact", 0)),
                    }
                )
            else:
                # 兼容旧 manifest：无元数据时回退 npz，并同样告警缺 bucket。
                npz = dict(np.load(path, allow_pickle=False))
                if "bucket" not in npz:
                    missing_bucket += 1
                items.append(
                    {
                        "id": os.path.basename(path),
                        "track_id": os.path.basename(path),
                        "duration_hours": float(npz.get("duration_hours", 0.005)),
                        "bucket": str(npz.get("bucket", "mid")),
                        "clean_solo": bool(npz.get("clean_solo", 1)),
                        "has_lyrics": bool(npz.get("has_lyrics", 1)),
                        "has_score": bool(npz.get("has_score", 0)),
                        "separation_artifact": bool(npz.get("separation_artifact", 0)),
                    }
                )
        if missing_bucket:
            print(f"[audit][WARN] {missing_bucket}/{len(items)} 条缺 bucket，"
                  f"已按 mid 计入；high_fast 比例可能偏低。请用新版 01 重提或补 bucket。",
                  file=sys.stderr)
        # Q4：真实模式按 track_id 去重累计整曲小时数。
        report = audit_manifest(items, dedup_tracks=True)

    with open(os.path.join(out, "audit.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "buckets.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["bucket", "hours"])
        for k, v in report["buckets"].items():
            w.writerow([k, v])
    print("[audit]", json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
