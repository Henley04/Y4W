"""SingingDomainAdapter：歌声域 192 维残差适配器（方案 §14，S1 可选）。

结构：LayerNorm → Linear(192→64) → SiLU → Linear(64→192)（零初始化输出）→
范数限制为 ``max_delta_norm`` → 残差加回 → L2 归一化。参数量 25,216。
默认 ``enabled=false``；只有独立 S1 训练并通过开发集验收后才启用。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DOMAIN_ADAPTER_VERSION


class SingingDomainAdapter(nn.Module):
    def __init__(
        self,
        dim: int = 192,
        hidden: int = 64,
        max_delta_norm: float = 0.20,
        zero_init_output: bool = True,
    ):
        super().__init__()
        dim, hidden = int(dim), int(hidden)
        if dim <= 0 or hidden <= 0:
            raise ValueError(f"[SingingDomainAdapter] dim/hidden 必须为正: {dim}/{hidden}")
        if max_delta_norm <= 0:
            raise ValueError(f"[SingingDomainAdapter] max_delta_norm 必须为正: {max_delta_norm}")
        self.dim = dim
        self.hidden = hidden
        self.max_delta_norm = float(max_delta_norm)
        self.version = DOMAIN_ADAPTER_VERSION

        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        if zero_init_output:
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        base = F.normalize(x.float(), p=2, dim=-1, eps=1e-8)
        raw = self.fc2(F.silu(self.fc1(self.norm(base)))).float()
        norm = raw.norm(dim=-1, keepdim=True)
        scale = (self.max_delta_norm / norm.clamp_min(1e-8)).clamp(max=1.0)
        return base + raw * scale - base  # 仅返回受限残差

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.dim:
            raise ValueError(f"[SingingDomainAdapter] 输入维度需为 {self.dim}，实际 {tuple(x.shape)}")
        if not torch.isfinite(x).all():
            raise ValueError("[SingingDomainAdapter] 输入含 NaN/Inf")
        base = F.normalize(x.float(), p=2, dim=-1, eps=1e-8)
        out = base + self.delta(x)
        return F.normalize(out, p=2, dim=-1, eps=1e-8)
