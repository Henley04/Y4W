"""VAE-SiFiGAN 归一化统计量：单一真源 = config/vae_stats.json。

设计约束（hotfix H1/H2）：
- 该文件是**版本管理的非生成文件**，与 01_extract_features.py 产出的
  outputs/features/stats.json 彻底解耦。01 重跑/清产物都不会影响这里的常量，
  从根上杜绝"缺 vae 键 → 回退 0/1 → decoder 输出 normalized 当 dB → 满量程噪声"。
- 训练骨架 / smoke 无权重路径：缺 stats 只告警放行（inject_vae_stats required=False）。
- 部署路径（08 / SVSSystem.infer / wrapper feat_domain="dB"）：拿不到常量必须
  **硬失败**（required=True / assert_vae_stats），因为归一化错了 = 音频静默错了。
"""
from __future__ import annotations

import os

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VAE_STATS_PATH = os.path.join(_ROOT, "config", "vae_stats.json")
REQUIRED_KEYS = ("logmsp_mean", "logmsp_scale", "num_mels", "vae_ckpt_sha256")


def load_vae_stats(path=None):
    """读取单一真源 JSON；返回 dict 或 None（不存在）。

    文件存在但缺键/维度不一致 → 直接 raise（不静默降级）。兼容历史
    ``{"vae": {...}}`` 包装格式，但写入方只应使用裸字典。
    """
    p = path or VAE_STATS_PATH
    if not os.path.exists(p):
        return None
    import json
    with open(p, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    if isinstance(d, dict) and "vae" in d and isinstance(d["vae"], dict):
        d = d["vae"]
    missing = [k for k in REQUIRED_KEYS if k not in d]
    if missing:
        raise RuntimeError(f"[vae_stats] {p} 缺键 {missing}；请运行 scripts/export_vae_stats.py")
    n = int(d["num_mels"])
    if len(d["logmsp_mean"]) != n or len(d["logmsp_scale"]) != n:
        raise RuntimeError(f"[vae_stats] {p} mean/scale 维度与 num_mels={n} 不符")
    return d


def inject_vae_stats(cfg, stats=None, required=False, context="build"):
    """把 VAE 常量注入 cfg.data.vae_*；返回是否注入成功。

    required=True（部署路径）且拿不到 → raise；否则告警放行（训练/smoke）。
    """
    st = stats if stats is not None else load_vae_stats()
    d = getattr(cfg, "data", None)
    if d is None:
        if required:
            raise RuntimeError(f"[{context}] cfg 无 data 节点，无法注入 VAE 统计量")
        return False
    if st is None:
        if required:
            raise RuntimeError(
                f"[{context}] vocoder.arch=vae_sifigan 但找不到 VAE 统计量 "
                f"({VAE_STATS_PATH})。部署路径禁止静默降级——请运行 "
                "scripts/export_vae_stats.py 从预训练 checkpoint 导出常量。"
            )
        print(f"[{context}] 警告: 找不到 {VAE_STATS_PATH}；训练/skoke 路径放行，"
              "但 decoder/losses 将用未归一化的 dB L1（量纲失衡），部署路径会硬失败。")
        return False
    d.vae_mean = st["logmsp_mean"]
    d.vae_scale = st["logmsp_scale"]
    d.vae_ckpt_sha256 = st["vae_ckpt_sha256"]
    return True


def assert_vae_stats(cfg, context="deploy"):
    """部署路径硬失败断言：arch=vae_sifigan 且常量缺失/不完整 → raise。"""
    if str(getattr(getattr(cfg, "vocoder", None), "arch", "")) != "vae_sifigan":
        return True
    d = getattr(cfg, "data", None)
    mean = getattr(d, "vae_mean", None) if d is not None else None
    scale = getattr(d, "vae_scale", None) if d is not None else None
    sha = getattr(d, "vae_ckpt_sha256", "") if d is not None else ""
    if (not isinstance(mean, (list, tuple)) or not isinstance(scale, (list, tuple))
            or len(mean) == 0 or len(mean) != len(scale) or not sha):
        raise RuntimeError(
            f"[{context}] VAE 统计量缺失或不完整（mean/scale/sha256）。"
            "部署路径禁止以 0/1 回退运行——归一化错会让音频静默错误。"
            "请用 08_infer / SVSSystem.infer 的正规入口，或注入 config/vae_stats.json。"
        )
    return True
