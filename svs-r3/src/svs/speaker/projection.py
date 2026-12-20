"""IdentityBridge：192 维原始身份向量 → 256 维 SVS 条件空间（方案 §12）。

    z = normalize(Q e + Δ(e)),  Q = [I_192; 0] (固定 buffer, Q^T Q = I)

* 初始 Δ ≡ 0（up 层零初始化）：``cos(Qe1, Qe2) == cos(e1, e2)``，接入时精确保持
  原始声纹空间几何；后 64 维初始为零，不凭空产生新音色信息；
* 可训练参数仅低秩残差分支 ``192×rank + rank×256``（rank=16 → 7,168）；
* 残差范数被硬限制在 ``residual_limit`` 内，防止小数据过拟合破坏预训练空间。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IDENTITY_BRIDGE_VERSION

IDENTITY_BRIDGE_VERSION = IDENTITY_BRIDGE_VERSION


class IdentityBridge(nn.Module):
    def __init__(
        self,
        in_dim: int = 192,
        out_dim: int = 256,
        rank: int = 16,
        residual_limit: float = 0.15,
    ):
        super().__init__()
        in_dim, out_dim, rank = int(in_dim), int(out_dim), int(rank)
        if out_dim < in_dim:
            raise ValueError(f"[IdentityBridge] 需要 out_dim >= in_dim，收到 {out_dim} < {in_dim}")
        if rank <= 0:
            raise ValueError(f"[IdentityBridge] rank 必须为正整数，收到 {rank}")
        if residual_limit <= 0:
            raise ValueError(f"[IdentityBridge] residual_limit 必须为正，收到 {residual_limit}")

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.residual_limit = float(residual_limit)
        self.version = IDENTITY_BRIDGE_VERSION

        q = torch.zeros(out_dim, in_dim, dtype=torch.float32)
        q[:in_dim, :] = torch.eye(in_dim, dtype=torch.float32)
        self.register_buffer("q", q)

        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up = nn.Linear(rank, out_dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def residual(self, identity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (base, delta)：base=Qe（单位范数嵌入），delta 范数受 residual_limit 限制。"""
        e = F.normalize(identity.float(), p=2, dim=-1, eps=1e-8)
        base = F.linear(e, self.q)
        raw = self.up(F.silu(self.down(e))).float()
        norm = raw.norm(dim=-1, keepdim=True)
        scale = (self.residual_limit / norm.clamp_min(1e-8)).clamp(max=1.0)
        return base, raw * scale

    def forward(self, identity: torch.Tensor) -> torch.Tensor:
        if identity.shape[-1] != self.in_dim:
            raise ValueError(
                f"[IdentityBridge] 输入维度需为 {self.in_dim}，实际 {tuple(identity.shape)}")
        if not torch.isfinite(identity).all():
            raise ValueError("[IdentityBridge] 输入身份向量含 NaN/Inf")
        base, delta = self.residual(identity)
        out = F.normalize(base + delta, p=2, dim=-1, eps=1e-8)
        return out
