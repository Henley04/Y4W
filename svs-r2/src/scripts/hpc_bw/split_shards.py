#!/usr/bin/env python3
"""按曲目(track_id)分片 manifest：整曲所有分段必须同片，再按总时长 LPT 均衡。"""
import json
import os
import sys

NS = int(sys.argv[1]) if len(sys.argv) > 1 else 32
MAN = "/work1/share/henley979/svs-data/datasets/_converted/manifest.jsonl"
OUT = "/work1/share/henley979/svs-data/feat_parts/shards"

rows = [json.loads(l) for l in open(MAN, encoding="utf-8") if l.strip()]
tracks = {}
for r in rows:
    tracks.setdefault(str(r.get("track_id") or r["id"]), []).append(r)

def dur(x):
    return float(x.get("seg_duration_hours") or x.get("duration_hours") or 0.0)

order = sorted(tracks.items(), key=lambda kv: -sum(dur(x) for x in kv[1]))
load = [0.0] * NS
buckets = [[] for _ in range(NS)]
for key, items in order:
    j = min(range(NS), key=lambda i: load[i])
    buckets[j].extend(items)
    load[j] += sum(dur(x) for x in items)

os.makedirs(OUT, exist_ok=True)
for i, b in enumerate(buckets):
    with open(os.path.join(OUT, "shard_%02d.jsonl" % i), "w", encoding="utf-8") as fh:
        for r in b:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print("tracks=%d items=%d shards=%d" % (len(tracks), len(rows), NS))
print("items/shard:", [len(b) for b in buckets])
print("hours/shard:", [round(x, 3) for x in load])
