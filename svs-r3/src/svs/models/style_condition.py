"""tension 第 6 旋钮：学习式 FiLM 控制层（ControlNet 式零初始化）。

与另外五个确定性 DSP 旋钮不同，tension 是**唯一需要学习**的控制量（FINAL_PLAN §5）：
慢变量进主干 —— 用 FiLM 调制解码器 hidden（50 Hz 主干 / 200 Hz 高速支路），
物理语义由 Step6 数据训练定义，不在此文件硬编码。

两条硬契约（同时满足）：
1. **零位恒等（结构性）**：FiLM 调制量 (gamma, beta) 显式乘以 tension，
   故 tension=0 时 gamma=beta=0 恒成立，`h*(1+gamma)+beta == h` 逐位相等，
   **训练前后都成立**（不依赖权重是否为零）。
2. **加载瞬间不变（ControlNet 式零初始化）**：film 网络最后一层权重/bias 全零，
   因而即便 tension=±1，刚加载 Step3 权重时调制仍为零 —— 不破坏已训声学。
   Step6 只训本层（主干冻结）后再小 LR 联合，此时才逐步产生真实响应。

注入点：
- `apply_low`  -> 50 Hz 主干 hidden [B, dec_dim, T]；
- `apply_high` -> 200 Hz 高速支路 hidden [B, high_dim, T]。
全量 200 Hz 后两者长度同为 T200；旧的 50 Hz forward 路径主干为 T50、支路 T200，
FiLM 逐帧生成 [B,C,T]，天然按各自 hidden 长度对齐，无需外部插值。

tension 输入约定：signed [-1,1]，neutral=0。支持标量 / [B] / [B,T] / [B,1,T]。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class StyleCondition(nn.Module):
    """学习式 tension FiLM：tension -> 主干/支路逐通道 (gamma,beta)，零初始化。"""

    def __init__(self, cfg, dec_dim: int, high_dim: int):
        super().__init__()
        m = getattr(cfg, "model", None)
        hidden = int(getattr(m, "style_hidden", 32)) if m is not None else 32
        self.dec_dim = int(dec_dim)
        self.high_dim = int(high_dim)
        # 用 1x1 conv 处理 [B,1,T] 逐帧 tension -> [B,2C,T]，天然支持逐帧曲线。
        self.film_low = nn.Sequential(
            nn.Conv1d(1, hidden, 1), nn.SiLU(), nn.Conv1d(hidden, 2 * self.dec_dim, 1)
        )
        self.film_high = nn.Sequential(
            nn.Conv1d(1, hidden, 1), nn.SiLU(), nn.Conv1d(hidden, 2 * self.high_dim, 1)
        )
        self.zero_init()

    def zero_init(self):
        """ControlNet 式：最后一层零初始化，加载瞬间任意 tension 输出零调制。"""
        for seq in (self.film_low, self.film_high):
            last = seq[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    @staticmethod
    def _as_b1t(tension, like: torch.Tensor) -> torch.Tensor:
        """把 tension 规范成 [B,1,T]，dtype/device 与 like 对齐。"""
        B, _, T = like.shape
        t = torch.as_tensor(tension, device=like.device, dtype=like.dtype)
        if t.dim() == 0:
            t = t.view(1, 1, 1).expand(B, 1, T)
        elif t.dim() == 1:
            if t.shape[0] != B:
                raise ValueError(f"tension [B] 批大小 {t.shape[0]} != {B}")
            t = t.view(B, 1, 1).expand(B, 1, T)
        elif t.dim() == 2:
            # [B,T] 或 [B,1]
            if t.shape[1] == 1:
                t = t.expand(B, T)
            t = t.unsqueeze(1)
        elif t.dim() == 3:
            if t.shape[1] != 1:
                raise ValueError(f"tension [B,1,T] 第二维须为 1，实际 {tuple(t.shape)}")
        else:
            raise ValueError(f"tension 维度非法: {tuple(t.shape)}")
        if t.shape[-1] != T:
            raise ValueError(f"tension 帧数 {t.shape[-1]} != hidden 帧数 {T}")
        return t

    @staticmethod
    def _is_neutral(tension) -> bool:
        if tension is None:
            return True
        if torch.is_tensor(tension):
            return bool(torch.all(tension == 0))
        # numpy 标量/数组或 python 标量：用 numpy 判断全零，兼容逐帧曲线。
        arr = np.asarray(tension)
        return bool(np.all(arr == 0))

    def apply_low(self, h: torch.Tensor, tension) -> torch.Tensor:
        """50 Hz 主干 FiLM 注入。tension=0 逐位恒等（返回原对象）。"""
        if self._is_neutral(tension):
            return h
        t = self._as_b1t(tension, h)
        raw = self.film_low(t)                       # [B,2C,T]
        g, b = raw.chunk(2, dim=1)                   # each [B,C,T]
        # 结构性零位恒等：乘 t 使 tension=0 时调制严格为 0（训练前后均成立）。
        g = g * t
        b = b * t
        return h * (1.0 + g) + b

    def apply_high(self, h: torch.Tensor, tension) -> torch.Tensor:
        """200 Hz 高速支路 FiLM 注入。tension=0 逐位恒等（返回原对象）。"""
        if self._is_neutral(tension):
            return h
        t = self._as_b1t(tension, h)
        raw = self.film_high(t)
        g, b = raw.chunk(2, dim=1)
        g = g * t
        b = b * t
        return h * (1.0 + g) + b

    def neutral_identity(self, h_low, h_high):
        """零位恒等自检：tension=0 时两个注入点输出均与输入同一对象（逐位相等）。"""
        lo = self.apply_low(h_low, 0.0)
        hi = self.apply_high(h_high, 0.0)
        return lo, hi
