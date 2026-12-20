"""声学侧学习率调度：linear warmup + cosine 衰减（FINAL_PLAN §7.2 兑现）。

设计要点：
- 纯函数式构建 ``LambdaLR``，不引入新依赖；优化器仍由各训练脚本创建（AdamW，
  与文档 §7.2 一致），本模块只负责按 ``cfg.train`` 生成 lr_lambda。
- warmup 从极小因子线性升到 1，之后 cosine 从 1 平滑降到 ``min_lr_ratio``。
- ``warmup_steps=0`` 且 ``lr_schedule='none'`` 时返回常数调度（与旧行为逐位一致），
  因此 smoke / 不开启调度的训练完全不受影响。
- 与 07 声码器脚本的 CosineAnnealingLR 相互独立（07 自己管 scheduler，不走这里）。
"""
from __future__ import annotations

import math

import torch
from torch.optim.lr_scheduler import LambdaLR


def build_acoustic_scheduler(cfg, optimizer):
    """按 cfg.train 构建声学侧调度器。

    读取字段（均带默认值，缺字段时退化为常数 LR）：
      - train.lr_schedule: 'cosine' | 'none'（默认 'none'，保持旧行为）
      - train.warmup_steps: int（默认 0）
      - train.min_lr_ratio: float（默认 0.1，仅 cosine 用）

    返回的 LambdaLR 在每步 ``scheduler.step()`` 时按全局步数计算因子，
    与 Trainer 的梯度累积解耦（Trainer 每个 optimizer.step 调一次）。
    """
    t = getattr(cfg, "train", None)
    sched_name = str(getattr(t, "lr_schedule", "none") or "none").lower() \
        if t is not None else "none"
    warmup = max(0, int(getattr(t, "warmup_steps", 0) or 0)) if t is not None else 0
    min_ratio = float(getattr(t, "min_lr_ratio", 0.1)) if t is not None else 0.1
    total = max(1, int(getattr(t, "max_steps", 1))) if t is not None else 1
    min_ratio = min(1.0, max(0.0, min_ratio))

    if sched_name == "none" and warmup == 0:
        # 常数 LR：显式返回 factor=1 的 LambdaLR，行为与不挂 scheduler 一致。
        return LambdaLR(optimizer, lr_lambda=lambda _step: 1.0)

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if sched_name != "cosine":
            return 1.0
        # cosine 衰减：warmup 之后从 1 平滑降到 min_ratio。
        decay_steps = max(1, total - warmup)
        p = min(1.0, max(0.0, (step - warmup) / float(decay_steps)))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)
