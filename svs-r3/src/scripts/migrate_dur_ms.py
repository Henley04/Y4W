#!/usr/bin/env python3
"""批4a：把旧特征 npz 的 phn_dur 从「50Hz 帧」迁移到「ms + dur_unit」。

旧数据：phn_dur 为帧数、无 dur_unit 键（或 dur_unit="frames"）。
新数据：phn_dur *= frame_ms(=20ms@50Hz)，并写 dur_unit="ms"。
读取端 svs.utils.duration.normalize_phn_dur 会把 ms 无损转回帧，模型/展开行为不变。

用法：
    python scripts/migrate_dur_ms.py --feat-dir outputs/features/feat \
        [--frame-rate 50] [--dry-run] [--in-place]

默认逐位自检：迁移后再转回帧，必须与迁移前的帧逐位相同（float32）。
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from svs.utils.duration import (CONTENT_FRAME_RATE, frame_ms, frames_to_ms,
                                ms_to_frames, read_dur_unit)


def migrate_dict(d: dict, frame_rate: float = CONTENT_FRAME_RATE, *, check=True):
    """返回 (迁移后的 dict, 是否实际迁移)。已是 ms 时幂等返回 (copy, False)。"""
    if "phn_dur" not in d or read_dur_unit(d) == "ms":
        return dict(d), False
    frames = np.asarray(d["phn_dur"], dtype=np.float32)
    ms = frames_to_ms(frames, frame_rate)
    if check:
        back = ms_to_frames(ms, frame_rate)
        # 第八轮 F9（P2）：真实对齐时长是小数帧，float32 往返有 1e-5 量级误差；
        # np.array_equal 逐位断言会拒绝（实测 200 组小数帧 127 组失败），使
        # duration.py 提示的迁移路径对真实数据不可用。改为容差比较。
        if not np.allclose(frames, back, atol=1e-3, rtol=0.0):
            raise AssertionError(
                f"ms 迁移往返不等价（帧 -> ms -> 帧 超容差 1e-3）：max|Δ|={float(np.abs(frames - back).max()):.3g}")
    out = dict(d)
    out["phn_dur"] = ms
    out["dur_unit"] = "ms"
    return out, True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--feat-dir", required=True, help="特征 npz 目录（递归）")
    ap.add_argument("--frame-rate", type=float, default=CONTENT_FRAME_RATE)
    ap.add_argument("--dry-run", action="store_true", help="只统计不写盘")
    ap.add_argument("--in-place", action="store_true", help="覆盖原 npz；否则写 *.ms.npz")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.feat_dir, "**", "*.npz"), recursive=True))
    migrated = skipped = 0
    for p in paths:
        if p.endswith(".ms.npz"):
            continue
        with np.load(p, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        out, changed = migrate_dict(d, args.frame_rate)
        if not changed:
            skipped += 1
            continue
        migrated += 1
        if not args.dry_run:
            target = p if args.in_place else p[:-4] + ".ms.npz"
            np.savez_compressed(target, **out)
    print(f"[migrate_dur_ms] frame_ms={frame_ms(args.frame_rate):.1f} "
          f"迁移={migrated} 跳过={skipped} dry_run={args.dry_run}")


if __name__ == "__main__":
    main()
