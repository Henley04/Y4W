#!/usr/bin/env python3
"""把 GTSinger 日语子集 / JVS-MuSiC / 自录集 / 大库统一成一份音频清单。

输入 CSV/JSONL，字段建议：
  id, audio_path, source, singer_id, duration_hours, clean_solo, has_lyrics,
  has_score, alignment_level(0-4), bucket, separation_artifact
其中 alignment_level 对应五级分层：
  0 纯音频 / 1 可信歌词无时标 / 2 自动听写歌词 / 3 可信歌词+乐谱 / 4 人工精标
输出供 01_extract_features.py 使用的 manifest，并打印五级分层与四格统计。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter

from scripts_common import add_common_args

LEVELS = ["纯音频", "可信歌词无时标", "自动听写歌词", "可信歌词+乐谱", "人工精标"]


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__), __doc__)
    p.add_argument("--input", required=True, help="来源元数据 CSV/JSONL")
    p.add_argument("--output", required=True, help="统一音频清单 JSONL")
    p.add_argument("--strict", action="store_true",
                   help="检出重复条目或缺失音频文件时以非零码退出（供训练前数据门使用）")
    args = p.parse_args()

    rows = []
    if args.input.endswith(".jsonl"):
        with open(args.input, "r", encoding="utf-8") as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
    else:
        with open(args.input, "r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))

    out_rows = []
    level_count = Counter()
    bucket_count = Counter()
    for r in rows:
        level = int(float(r.get("alignment_level", 0)))
        level = max(0, min(4, level))
        level_count[LEVELS[level]] += float(r.get("duration_hours", 0) or 0)
        bucket = r.get("bucket", "mid")
        bucket_count[bucket] += float(r.get("duration_hours", 0) or 0)
        out_rows.append(
            {
                "id": r.get("id", os.path.basename(r["audio_path"])),
                "audio_path": r["audio_path"],
                "source": r.get("source", "unknown"),
                "singer_id": int(float(r.get("singer_id", 0) or 0)),
                "duration_hours": float(r.get("duration_hours", 0) or 0),
                "clean_solo": int(float(r.get("clean_solo", 1) or 1)),
                "has_lyrics": int(float(r.get("has_lyrics", level >= 1) or 0)),
                "has_score": int(float(r.get("has_score", level >= 3) or 0)),
                "alignment_level": level,
                "bucket": bucket,
                "separation_artifact": int(float(r.get("separation_artifact", 0) or 0)),
            }
        )
    # ---- 数据门：重复条目 + 缺文件检测（TRAINING_PRE_TODO §3.1）----
    seen_id, seen_path = {}, {}
    dup_id, dup_path = [], []
    for i, r in enumerate(out_rows):
        rid = r["id"]
        if rid in seen_id:
            dup_id.append((seen_id[rid], i, rid))
        else:
            seen_id[rid] = i
        ap = os.path.abspath(r["audio_path"])
        if ap in seen_path:
            dup_path.append((seen_path[ap], i, r["audio_path"]))
        else:
            seen_path[ap] = i
    missing = [r["audio_path"] for r in out_rows if not os.path.isfile(r["audio_path"])]
    # 缺文件在合成/清单构建阶段可能属正常（音频稍后落盘）；仅在 --strict 下视为失败
    if dup_id or dup_path:
        print(f"[manifest][WARN] 重复 id: {len(dup_id)} 条; 重复 audio_path: {len(dup_path)} 条")
        for a, b, rid in dup_id[:5]:
            print(f"[manifest][WARN]   dup id #{a}/#{b}: {rid}")
        for a, b, ap in dup_path[:5]:
            print(f"[manifest][WARN]   dup path #{a}/#{b}: {ap}")
    if missing:
        print(f"[manifest][WARN] 缺失音频文件: {len(missing)}/{len(out_rows)} 条（前 5: {missing[:5]}）")
    # 默认仅告警（保持旧调用方行为）；--strict 时重复或缺失都视为失败
    strict_fail = args.strict and bool(dup_id or dup_path or missing)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[manifest] {len(out_rows)} 条 -> {args.output}")
    print("[manifest] 五级分层(小时):", {k: round(v, 2) for k, v in level_count.items()})
    print("[manifest] 四格(小时):", {k: round(v, 2) for k, v in bucket_count.items()})
    if strict_fail:
        print("[manifest][FAIL] --strict 数据门未通过（存在重复条目或缺失文件）")
        sys.exit(1)
    if dup_id or dup_path or missing:
        print("[manifest] 提示：加 --strict 可使重复/缺失在数据门中判失败")


if __name__ == "__main__":
    main()
