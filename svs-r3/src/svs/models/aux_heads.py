"""短时/事件声学辅助头（200Hz，挂解码器高速支路）。"""
from __future__ import annotations

import torch
import torch.nn as nn

from .modules import ConvNorm

AUX_OUT_DIM = 5  # 3 分带能量 + RMS + 正向谱通量（见 svs/utils/short_features.py）


class ShortTimeAuxHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = AUX_OUT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            ConvNorm(in_dim, in_dim, 5),
            nn.Conv1d(in_dim, out_dim, 1),
        )

    def forward(self, h, mask=None):
        # mask [B,1,T] 可选：padding 帧输出清零（与 ConvNorm mask 语义一致）
        if mask is None:
            return self.net(h)  # [B, out_dim, T]
        x = self.net[0](h, mask=mask)
        y = self.net[1](x)
        return y * mask
