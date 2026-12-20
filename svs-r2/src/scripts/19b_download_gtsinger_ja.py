#!/usr/bin/env python3
"""下载 GTSinger 日语部分（processed/Japanese/metadata.json 引用的 2000 条歌声 wav）。

ModelScope 仓库 AI-ModelScope/GTSinger（45GB 多语言）；只拉日语歌声 wav（约 3.3GB）+ 日语
processed 元数据，不下载其他语言、Speech、TextGrid/MusicXML。公开 resolve 接口可直连，
不写任何密钥到磁盘。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

BASE = "https://www.modelscope.cn/datasets/AI-ModelScope/GTSinger/resolve/master/"
META_REL = "processed/Japanese/metadata.json"


def _fetch(url, dst, retries=4):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    last = None
    for k in range(retries):
        try:
            r = requests.get(url, stream=True, timeout=120,
                             headers={"User-Agent": "svs-data-fetch/1.0"})
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            n = 0
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    if chunk:
                        fh.write(chunk); n += len(chunk)
            if n < 1000:
                raise RuntimeError(f"tiny file {n}")
            os.replace(tmp, dst)
            return n
        except Exception as exc:
            last = exc
            time.sleep(1.0 + k)
    raise RuntimeError(f"download failed {url}: {last}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets"))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    root = os.path.join(os.path.abspath(args.datasets), "GTSinger")
    meta_path = os.path.join(root, "processed/Japanese/metadata.json")
    if not os.path.exists(meta_path):
        os.makedirs(os.path.dirname(meta_path), exist_ok=True)
        _fetch(BASE + META_REL, meta_path)
    meta = json.load(open(meta_path, "r", encoding="utf-8"))
    wavs = [e["wav_fn"] for e in meta if e.get("wav_fn")]
    todo = []
    for rel in wavs:
        dst = os.path.join(root, rel)
        # 24-bit 48k 日语片段均 > 100KB；已有且非 .part 视为完成（size > 1KB）
        if not (os.path.exists(dst) and os.path.getsize(dst) > 1000):
            todo.append((rel, dst))
    print(f"[gtsinger-ja] entries={len(meta)} wavs={len(wavs)} todo={len(todo)} -> {root}", flush=True)
    t0 = time.time(); done = 0; total_bytes = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_fetch, BASE + urllib.parse.quote(rel), dst): rel for rel, dst in todo}
        for fut in as_completed(futs):
            rel = futs[fut]
            try:
                total_bytes += fut.result(); done += 1
            except Exception as exc:
                print(f"[FAIL] {rel}: {exc}", file=sys.stderr, flush=True)
            if done % 100 == 0:
                print(f"[gtsinger-ja] {done}/{len(todo)} {total_bytes/1e9:.2f}GB {time.time()-t0:.1f}s", flush=True)
    print(f"[gtsinger-ja] done={done}/{len(todo)} bytes={total_bytes/1e9:.3f}GB secs={time.time()-t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
