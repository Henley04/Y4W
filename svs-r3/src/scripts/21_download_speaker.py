#!/usr/bin/env python3
"""下载/校验并锁定冻结身份编码器权重（方案 §7.2）。

默认按 ``svs/speaker/backend.py::BACKEND_SPECS`` 处理全部候选；``--models`` 可只处理
子集（本轮切片只锁定 ERes2NetV2，CAM++ / ECAPA 条目保留待用）。

解析顺序（每个模型）：
1. 已存在的 ``pretrained/speaker/<name>/<filename>``（当前仓库权重位置）；
2. 仓库根同名文件（历史手工下载位置）；
3. ModelScope ``snapshot_download(model_id, revision=...)``。

锁定规则：已存在 lock 条目则 SHA256 必须完全一致（不一致即报错）；复制后再次校验
目标文件；最后原子写 ``config/speaker_weights.lock.json``。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from svs.speaker.backend import BACKEND_SPECS  # noqa: E402
from svs.speaker.config import resolve_repo_path, sha256_file  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="*", default=None,
                   help="只处理指定后端名（默认全部；本轮仅需 eres2netv2）")
    p.add_argument("--lock", default="config/speaker_weights.lock.json")
    p.add_argument("--root", default="pretrained/speaker")
    args = p.parse_args()

    selected = [str(m).strip().lower() for m in (args.models or [])]
    unknown = [m for m in selected if m not in BACKEND_SPECS]
    if unknown:
        raise SystemExit(f"[21][FATAL] 未知模型: {unknown}（支持 {sorted(BACKEND_SPECS)}）")

    root_dir = resolve_repo_path(args.root)
    lock_path = resolve_repo_path(args.lock)
    os.makedirs(root_dir, exist_ok=True)
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)

    old = {}
    if os.path.isfile(lock_path):
        with open(lock_path, "r", encoding="utf-8") as fh:
            old = json.load(fh) or {}
    result = dict(old)

    for name, spec in BACKEND_SPECS.items():
        if selected and name not in selected:
            continue
        filename = spec["filename"]
        dst = os.path.join(root_dir, name, filename)
        candidates = [
            dst,
            os.path.join(ROOT, filename),
        ]
        src = next((c for c in candidates if os.path.isfile(c)), None)
        if src is None:
            from modelscope.hub.snapshot_download import snapshot_download

            cached = os.path.join(str(snapshot_download(spec["model_id"], revision=spec["revision"])), filename)
            if not os.path.isfile(cached):
                raise FileNotFoundError(f"[21][FATAL] ModelScope 快照缺少权重文件: {cached}")
            src = cached

        digest = sha256_file(src)
        if name in old:
            expected = str(old[name].get("sha256", "")).strip().lower()
            if expected and digest != expected:
                raise RuntimeError(f"[21][FATAL] {name}: checksum mismatch file={digest} lock={expected}")

        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy2(src, dst)
        if sha256_file(dst) != digest:
            raise RuntimeError(f"[21][FATAL] {name}: copy corrupted -> {dst}")

        result[name] = {
            "model_id": spec["model_id"],
            "revision": spec["revision"],
            "filename": filename,
            "architecture": spec["architecture"],
            "embedding_size": int(spec["embedding_size"]),
            "sha256": digest,
            "bytes": os.path.getsize(dst),
        }
        print(f"[21] {name}: {digest} ({os.path.getsize(dst):,} bytes) <- {src}")

    tmp = lock_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, lock_path)
    print(f"[21] lock 已更新: {lock_path}（条目: {sorted(result)}）")


if __name__ == "__main__":
    main()
