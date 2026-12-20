"""一次性导出 VAE-SiFiGAN 的 logmsp 归一化统计量（单一真源）。

从 checkpoint 的 state_dict 取 buffer `logmsp_mean`/`logmsp_scale`（80 维，dB 域），
写入 **config/vae_stats.json**（版本管理的非生成文件），并记录 checkpoint 的 sha256
指纹。hotfix H1：常量不再写进 outputs/features/stats.json（那个文件由 01 产出、
重跑即覆盖，且位于 smoke 产物目录）。之后 02/03/04/losses/decoder 只读这个独立文件，
不依赖 80MB 权重；声码器 wrapper 构造时强制比对自身 buffer 与该文件的统计量，
max|diff|>1e-6 直接报错退出，防止换 checkpoint 后静默失配。

用法：
    python scripts/export_vae_stats.py \
        --checkpoint pretrained/vaesifigan/vaesifigan.pkl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch

from svs.utils.vae_stats import VAE_STATS_PATH


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=os.path.join(
        _ROOT, "pretrained", "vaesifigan", "vaesifigan.pkl"))
    ap.add_argument("--stats", default=VAE_STATS_PATH,
                    help="单一真源路径（默认 config/vae_stats.json，纳入版本管理）")
    args = ap.parse_args()

    if not os.path.exists(args.checkpoint):
        raise SystemExit(f"[export_vae_stats] checkpoint 不存在: {args.checkpoint}")

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model_sd = ck["model"]
    if "logmsp_mean" not in model_sd or "logmsp_scale" not in model_sd:
        raise SystemExit("[export_vae_stats] checkpoint 缺 logmsp_mean/logmsp_scale buffer")

    mean = model_sd["logmsp_mean"].detach().cpu().float().numpy().tolist()
    scale = model_sd["logmsp_scale"].detach().cpu().float().numpy().tolist()
    if len(mean) != len(scale):
        raise SystemExit("[export_vae_stats] mean/scale 维度不一致")

    digest = sha256_file(args.checkpoint)

    # 裸字典写入单一真源（load_vae_stats 也兼容历史 {"vae": {...}} 包装，但不再产出它）
    stats = {
        "logmsp_mean": mean,
        "logmsp_scale": scale,
        "num_mels": len(mean),
        "vae_ckpt_sha256": digest,
        "source_checkpoint": os.path.relpath(args.checkpoint, _ROOT),
        "note": "VAE-SiFiGAN 自带 logmsp(dB) 归一化统计量；02/03/04/losses/decoder 的"
                "单一真源。与 01 产出的 outputs/features/stats.json 彻底解耦；"
                "wrapper 构造时会与自身 checkpoint buffer 强制比对（>1e-6 报错）。",
    }

    os.makedirs(os.path.dirname(args.stats), exist_ok=True)
    with open(args.stats, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    print(f"[export_vae_stats] 写入 {args.stats}")
    print(f"  num_mels={len(mean)} sha256={digest[:16]}...")
    print(f"  mean[:3]={[round(x, 3) for x in mean[:3]]} scale[:3]={[round(x, 3) for x in scale[:3]]}")


if __name__ == "__main__":
    main()
