#!/usr/bin/env python3
"""数据时长口径统计（第五轮专家建议 P0-2：澄清「15h 路线」实际数据量）。

对 manifest.jsonl 统计至少四种时长口径，避免用一个名字指代不同量：

    raw_hours     : manifest 的 duration_hours / seg_duration_hours（原始文件标注）
    valid_hours   : valid_len / mel_frame_rate（有效 segment 帧）
    voiced_hours  : npz 中 voicing>threshold 的帧数 / mel_frame_rate（去静音有声）
    train_hours   : 按 train split 消费的 valid_hours
    val_hours     : 按 val split 消费的 valid_hours

并统计 unique tracks/singers 与 by_singer / by_source / by_alignment_level /
by_reference_is_target 小时分布。所有口径输出为 JSON，绝不把标称名当实测值。

用法：
    python scripts/report_manifest_stats.py \
        --manifest outputs/gate_gpu_20261217/real_data/features/manifest.jsonl \
        --out outputs/manifest_stats.json
    # 可选 --frame-rate 200 --val-frac 0.1 --split-mode track --seed 1234
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np


def _num(item, keys, default=None):
    for k in keys:
        if k not in item:
            continue
        try:
            v = float(np.asarray(item[k]).reshape(-1)[0])
            if math.isfinite(v):
                return v
        except (TypeError, ValueError, IndexError):
            continue
    return default


def _source_of(item):
    for k in ("source", "corpus", "dataset", "dataset_name"):
        if item.get(k) not in (None, ""):
            return str(item[k])
    text = " ".join(str(item.get(k, "") or "") for k in
                    ("audio_path", "id", "track_id", "feature_path")).lower()
    for token, name in (("gtsinger", "gtsinger_ja"), ("namine", "namine"),
                        ("jacappella", "jacappella"), ("pjs", "pjs_corpus"),
                        ("oniku", "oniku"), ("kiritan", "kiritan"),
                        ("jsut", "jsut_song"), ("jvs", "jvs"),
                        ("soulx", "soulx_singer_jp")):
        if token in text:
            return name
    return "unknown"


def _alignment_level(item):
    # 优先显式字段；否则由 has_score/has_lyrics 推断（S: 有谱面+ lyric；A:  lyric+对齐；B: 仅对齐）。
    v = item.get("alignment_level") or item.get("tier") or item.get("grade")
    if v not in (None, ""):
        return str(v)
    has_score = int(_num(item, ("has_score",), 0) or 0)
    has_lyrics = int(_num(item, ("has_lyrics",), 0) or 0)
    if has_score and has_lyrics:
        return "S"
    if has_lyrics:
        return "A"
    return "B"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--frame-rate", type=float, default=200.0)
    p.add_argument("--voiced-threshold", type=float, default=0.5)
    p.add_argument("--val-frac", type=float, default=0.1,
                   help="若 manifest 无 split 字段，按曲目级伪切分估算 train/val 小时")
    p.add_argument("--split-mode", default="track", choices=["track", "singer"])
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--nominal-route-name", default="15h")
    args = p.parse_args()

    items = []
    with open(args.manifest, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    per = []
    tracks, singers = set(), set()
    by_singer, by_source, by_align, by_ref = (defaultdict(float) for _ in range(4))
    for idx, it in enumerate(items):
        raw = _num(it, ("duration_hours", "seg_duration_hours"), None)
        vlen = _num(it, ("valid_len",), None)
        valid = (vlen / args.frame_rate / 3600.0) if vlen is not None else None
        # voiced：优先 npz voicing；缺 npz 时退回 raw*voiced_ratio 不可猜，标 None。
        voiced = None
        fp = it.get("feature_path")
        if fp and os.path.isfile(fp):
            try:
                with np.load(fp, allow_pickle=False) as z:
                    if "voicing" in z.files and vlen is not None:
                        v = np.asarray(z["voicing"]).reshape(-1)
                        n = min(len(v), int(vlen))
                        voiced = float((v[:n] > args.voiced_threshold).sum()) \
                            / args.frame_rate / 3600.0
            except Exception:
                voiced = None
        tid = str(it.get("track_id", "") or it.get("id", idx))
        sid = str(it.get("singer_id", "") or "unknown")
        tracks.add(tid)
        singers.add(sid)
        src = _source_of(it)
        align = _alignment_level(it)
        ref_target = int(_num(it, ("reference_is_target",), 0) or 0)
        split = str(it.get("split", "") or "")
        rec = {"idx": idx, "id": str(it.get("id", idx)), "track_id": tid,
               "singer_id": sid, "source": src, "alignment_level": align,
               "reference_is_target": ref_target, "split": split,
               "raw_hours": raw, "valid_hours": valid, "voiced_hours": voiced}
        per.append(rec)
        base = valid if valid is not None else (raw or 0.0)
        by_singer[sid] += base
        by_source[src] += base
        by_align[align] += base
        by_ref[str(ref_target)] += base

    def _sum(key):
        vals = [r[key] for r in per if r[key] is not None]
        return float(sum(vals)) if vals else None

    raw_h = _sum("raw_hours")
    valid_h = _sum("valid_hours")
    voiced_h = _sum("voiced_hours")

    # train/val：manifest 有 split 用它；否则按曲目/歌手分组做确定性伪切分（仅估算口径）。
    train_hours = val_hours = None
    split_basis = "manifest.split"
    if any(r["split"] for r in per):
        train_hours = sum(r["valid_hours"] or 0.0 for r in per
                          if r["split"] == "train" and r["valid_hours"] is not None)
        val_hours = sum(r["valid_hours"] or 0.0 for r in per
                        if r["split"] == "val" and r["valid_hours"] is not None)
    elif valid_h is not None:
        rng = np.random.RandomState(args.seed)
        groups = sorted({(r["singer_id"],) if args.split_mode == "singer" else (r["track_id"],)
                         for r in per})
        rng.shuffle(groups)
        n_val = max(1, int(len(groups) * args.val_frac)) if args.val_frac > 0 else 0
        val_groups = set(groups[:n_val])
        train_hours = val_hours = 0.0
        for r in per:
            g = (r["singer_id"],) if args.split_mode == "singer" else (r["track_id"],)
            h = r["valid_hours"] or 0.0
            if g in val_groups:
                val_hours += h
            else:
                train_hours += h
        split_basis = f"estimated:{args.split_mode},val_frac={args.val_frac},seed={args.seed}"

    report = {
        "manifest": os.path.abspath(args.manifest),
        "segments": len(per),
        "frame_rate": args.frame_rate,
        "nominal_route_name": args.nominal_route_name,
        "route_name_basis": "historical subset name (NOT the measured training hours)",
        "raw_hours": raw_h,
        "valid_hours": valid_h,
        "voiced_hours": voiced_h,
        "train_hours": train_hours,
        "val_hours": val_hours,
        "split_basis": split_basis,
        "unique_tracks": len(tracks),
        "unique_singers": len(singers),
        "hours_by_singer": {k: round(v, 6) for k, v in sorted(by_singer.items())},
        "hours_by_source": {k: round(v, 6) for k, v in sorted(by_source.items())},
        "hours_by_alignment_level": {k: round(v, 6) for k, v in sorted(by_align.items())},
        "hours_by_reference_is_target": {k: round(v, 6) for k, v in sorted(by_ref.items())},
        "per_segment": per,
        "note": ("四种口径不可混用：raw=原始标注；valid=有效 segment 帧；"
                 "voiced=去静音有声帧；train/val=实际切分消费的有效帧。"
                 "voiced_hours 为 None 表示对应 npz 缺失或无 voicing 字段，不做猜测。"),
    }
    print(f"[manifest_stats] segments={len(per)} raw={raw_h} valid={valid_h} "
          f"voiced={voiced_h} train={train_hours} val={val_hours} "
          f"tracks={len(tracks)} singers={len(singers)}")
    print(f"[manifest_stats] nominal_route_name={args.nominal_route_name} "
          f"({report['route_name_basis']})")
    if args.out:
        out = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print(f"[manifest_stats] 已写入 {out}")


if __name__ == "__main__":
    main()
