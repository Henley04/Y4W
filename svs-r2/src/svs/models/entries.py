"""两个训练入口：音频入口（SSL 窄瓶颈）与歌词入口（独立投影 + 边界分类头）。

硬约束：两入口各有独立低层投影（2-3 层），只在解码器中高层共享。
入口判别器 + GRL 加在共享层入口处（见 adversarial.py）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import ConvNorm


def build_projection(in_dim, out_dim, n_layers, hidden_dim=None):
    hidden_dim = hidden_dim or out_dim
    dims = [in_dim] + [hidden_dim] * max(0, n_layers - 1) + [out_dim]
    return nn.Sequential(*[ConvNorm(dims[i], dims[i + 1], 5) for i in range(len(dims) - 1)])


class AudioEntry(nn.Module):
    """离线 SSL 内容单元 -> 窄瓶颈投影 -> 共享解码器期望分布。

    SSL 单元按版本缓存，只在训练期存在；不开梯度的离线特征直接以 token id 输入。
    """

    def __init__(self, cfg, ssl_vocab: int):
        super().__init__()
        m = cfg.model
        d = m.d_model
        self.embed = nn.Embedding(ssl_vocab, d, padding_idx=0)
        # 窄瓶颈：d -> bn_dim -> dec_dim，显式压缩以阻止音频细节直穿解码器
        self.bottleneck = nn.Sequential(
            ConvNorm(d, m.bn_dim, 5),
            ConvNorm(m.bn_dim, m.bn_dim, 5),
            ConvNorm(m.bn_dim, m.dec_dim, 5),
        )

    @staticmethod
    def _project(x, layers, mask=None):
        for layer in layers:
            x = layer(x, mask=mask)
        return x

    def forward(self, ssl_units, mask=None):
        # ssl_units [B, T50] int；mask [B,1,T50] 可选，隔离变长 batch 的 padding。
        x = self.embed(ssl_units).transpose(1, 2)  # [B, d, T50]
        return self._project(x, self.bottleneck, mask=mask)  # [B, dec_dim, T50]


class LyricEntry(nn.Module):
    """歌词/乐谱帧级内容 -> 独立投影；附带边界分类辅助头（训练有、推理移除）。"""

    def __init__(self, cfg):
        super().__init__()
        m = cfg.model
        self.proj = build_projection(m.d_model, m.dec_dim, m.entry_proj_layers)
        # 边界头：当前帧是否位于音素边界 ±radius 帧内
        self.boundary_head = nn.Sequential(
            ConvNorm(m.dec_dim, m.dec_dim, 5),
            nn.Conv1d(m.dec_dim, 1, 1),
        )
        self.radius = m.boundary_radius
        # SSL 池化辅助监督的目标维度是 d_model；content 是 dec_dim。
        # 两者在默认配置里相等，但没理由强绑定——加一层投影消除隐式耦合。
        self.ssl_proj = (
            nn.Identity() if int(m.dec_dim) == int(m.d_model)
            else nn.Linear(int(m.dec_dim), int(m.d_model))
        )

    @staticmethod
    def _project(x, layers, mask=None):
        for layer in layers:
            x = layer(x, mask=mask)
        return x

    def project_ssl(self, content: torch.Tensor) -> torch.Tensor:
        """[B, dec_dim, T] -> [B, d_model, T]，供 SSL 池化辅助损失使用。"""
        if isinstance(self.ssl_proj, nn.Identity):
            return content
        return self.ssl_proj(content.transpose(1, 2)).transpose(1, 2)

    def forward(self, frame_hidden, return_boundary=False, mask=None):
        # frame_hidden [B, T50, d_model]；mask [B,1,T50] 可选。
        x = self._project(frame_hidden.transpose(1, 2), self.proj, mask=mask)  # [B, dec_dim, T50]
        if return_boundary:
            if mask is not None:
                b = self.boundary_head[0](x, mask=mask)
                return x, self.boundary_head[1](b).squeeze(1)
            return x, self.boundary_head(x).squeeze(1)  # [B, T50]
        return x

    def infer(self, frame_hidden, mask=None):
        """部署路径：移除边界头；mask 用于隔离变长 batch 的 padding。"""
        return self._project(frame_hidden.transpose(1, 2), self.proj, mask=mask)

    @staticmethod
    def boundary_target(phn_dur, total_frames, radius=1):
        """由音素时长构造边界标签 [B, T50]。"""
        B = phn_dur.shape[0]
        target = torch.zeros(B, total_frames, device=phn_dur.device)
        for i in range(B):
            d = phn_dur[i].clamp_min(1).round().long()
            edges = torch.cat([torch.zeros(1, device=d.device), d.cumsum(0)[:-1]])
            for e in edges:
                lo = max(0, int(e) - radius)
                hi = min(total_frames, int(e) + radius + 1)
                if lo < hi:
                    target[i, lo:hi] = 1.0
        return target
