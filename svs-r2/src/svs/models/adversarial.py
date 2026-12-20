"""共享层入口的入口判别器 + 梯度反转（训练期存在，部署端移除）。

目的：让两入口在共享解码器入口处的表征分布对齐，防止歌词入口「蹭」音频入口梯度，
同时不让解码器依赖入口特有的线索。GRL 使入口编码器学到不可区分的表征。

审查 P2（第五轮）：原 `AdaptiveAvgPool1d(1)` 沿整个时间轴平均，把 padding 帧也算进去；
batch 内有效帧比例变化会让判别信号漂移（实测同内容不同 padding 的 logit 差 0.038）。
传 `valid_len` 时改用帧级 mask 均值；不传则完全保留旧路径（state_dict 兼容）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import grad_reverse, ConvNorm


def _masked_avg_pool1d(x, valid_len):
    """[B,C,T] 沿时间轴只对 valid_len 内的帧求均值（无 valid_len 时退回全帧均值）。"""
    if valid_len is None:
        return x.mean(dim=-1)
    T = x.shape[-1]
    pos = torch.arange(T, device=x.device).unsqueeze(0)
    vl = valid_len.reshape(-1, 1).to(x.device)
    mask = (pos < vl).to(x.dtype)
    return (x * mask.unsqueeze(1)).sum(dim=-1) / mask.sum(dim=-1, keepdim=True).clamp_min(1.0)


class EntryDiscriminator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = cfg.model.dec_dim
        # 保留原 net 索引与 state_dict（0/1=ConvNorm，2=AdaptiveAvgPool1d，
        # 3=Flatten，4=Linear）。valid_len 路径只复用 0/1/3/4，不改动权重结构。
        self.net = nn.Sequential(
            ConvNorm(c, c, 5),
            ConvNorm(c, c, 5),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(c, 2),
        )

    def forward(self, shared_input, alpha=0.1, valid_len=None):
        # shared_input [B, dec_dim, T200]; label 0=audio, 1=lyric
        x = grad_reverse(shared_input, alpha)
        if valid_len is None:
            return self.net(x)
        h = self.net[1](self.net[0](x))
        h = _masked_avg_pool1d(h, valid_len)
        return self.net[4](self.net[3](h.unsqueeze(-1)))


def entry_adv_loss(disc, feat_audio, feat_lyric, alpha=0.1, valid_len=None):
    """返回判别器 CE；两路都经 GRL，编码器获得反向梯度。

    valid_len 提供时 pooling 只覆盖有效帧，消除 batch 内 padding 比例漂移。
    """
    logits_a = disc(feat_audio, alpha, valid_len=valid_len)
    logits_l = disc(feat_lyric, alpha, valid_len=valid_len)
    la = F.cross_entropy(logits_a, torch.zeros(logits_a.shape[0], device=logits_a.device, dtype=torch.long))
    lb = F.cross_entropy(logits_l, torch.ones(logits_l.shape[0], device=logits_l.device, dtype=torch.long))
    return (la + lb) * 0.5
