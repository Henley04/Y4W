"""零初始化 Mel Detail Refiner（第五轮专家建议 3.3；审查整改后契约）。

目标：在主干 80 维 log-mel(dB) 输出前加一个很小的后端细化模块，补偿"元音过平、
边界过硬、高频包络不连续、短时细节不足、低频主干+高速支路相加的局部伪影"。

设计契约（审查整改后的严格口径）：
- 只改谱包络/局部细节；**不读取 F0、voicing、时间/时长或任何锁定控制轨**。
  输入 ``event_hidden`` 必须是解码器高速支路在注入 F0 FiLM **之前**的投影
  （AcousticDecoder 中 ``high_in(low_trunk)``，F0-free）；旧实现把已注入 F0 的
  h2 传给 refiner 与模块声明矛盾，已修正。
- 可选显式事件列 ``event_feats``（is_start/is_end/is_short/min_dist，由 ScoreEncoder
  的时长/音素帧条件派生，不含 F0），用于 event_gate 在边界/起音/短音素区提高门值。
- 在归一化域（decoder.feat_norm）产生残差，保持 dB 输出契约不变；
- 输出投影 zero-init => 初始逐位恒等（neutral），加载旧 ckpt 无副作用；
- padding 帧（mask=0）残差严格为 0；
- 只监督 mel（不引入任何新 loss），参数量由 count_params.py 实测。

形式：
    M_hat_norm = M_norm + g_event * Delta_detail
    g_event = floor + (1-floor) * sigmoid(G(event_hidden) + E(event_feats) + b_event)
    Delta_detail = DWBlock(DWBlock(concat(M_norm, event_hidden_proj))) -> zero-init Conv1d(D)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DepthwiseSeparableBlock(nn.Module):
    """depthwise-separable 1D 残差块：DW Conv -> PW Conv -> dropout -> 残差。"""

    def __init__(self, channels, kernel=5, dilation=1, dropout=0.05):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.dw = nn.Conv1d(channels, channels, kernel, padding=pad,
                            dilation=dilation, groups=channels)
        self.pw = nn.Conv1d(channels, channels, 1)
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        y = self.dw(x)
        y = self.pw(y)
        y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        y = F.silu(y)
        y = self.dropout(y)
        if mask is not None:
            y = y * mask
        return x + 0.5 * y


class MelDetailRefiner(nn.Module):
    def __init__(self, feat_dim: int, cond_dim: int, dim: int = 128, blocks: int = 2,
                 kernel_size: int = 5, dilation=(1, 2), dropout: float = 0.05,
                 zero_init_output: bool = True, event_gate: bool = True,
                 event_feat_dim: int = 4, gate_floor: float = 0.25):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.event_gate = bool(event_gate)
        self.event_feat_dim = int(event_feat_dim)
        self.gate_floor = float(gate_floor)
        self.in_proj = nn.Conv1d(feat_dim + cond_dim, dim, 1)
        self.blocks = nn.ModuleList([
            _DepthwiseSeparableBlock(dim, kernel_size, int(dilation[i % len(dilation)]), dropout)
            for i in range(int(blocks))
        ])
        self.out_proj = nn.Conv1d(dim, feat_dim, 1)
        if zero_init_output:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        if self.event_gate:
            # 门只由 F0-free 的 event_hidden（内容/发音/事件特征）派生。
            self.gate_conv = nn.Conv1d(cond_dim, 1, 3, padding=1)
            # gate 初始偏 -2：sigmoid(-2)≈0.12，残差再乘 zero-init 输出 => 完全恒等。
            nn.init.zeros_(self.gate_conv.weight)
            nn.init.constant_(self.gate_conv.bias, -2.0)
            # 显式事件列的可学习门偏置（零初始化：初始仅靠固定事件先验，不破坏恒等）。
            self.gate_event = nn.Conv1d(self.event_feat_dim, 1, 1)
            nn.init.zeros_(self.gate_event.weight)
            nn.init.zeros_(self.gate_event.bias)

    @staticmethod
    def _event_prior(event_feats_bt):
        """固定事件先验 [B,T,E] -> [B,1,T]：起音/收音/短音素帧抬高门值。

        列顺序 = [is_start, is_end, is_short, min_dist]；稳定元音区三项均为 0。
        """
        if event_feats_bt is None or event_feats_bt.shape[-1] < 3:
            return None
        p = 2.0 * event_feats_bt[..., 0:1] + 2.0 * event_feats_bt[..., 1:2] \
            + 1.0 * event_feats_bt[..., 2:3]
        return p.transpose(1, 2)               # [B,1,T]

    def _normalize_event_feats(self, event_feats, T, device, dtype):
        """规范为 [B,T,E]；形状不匹配返回 None（退化为仅由 event_hidden 驱动）。"""
        if event_feats is None:
            return None
        ef = torch.as_tensor(event_feats, device=device, dtype=dtype)
        if ef.dim() == 2:
            ef = ef.unsqueeze(0)
        if ef.dim() != 3:
            return None
        if ef.shape[-1] != self.event_feat_dim and ef.shape[1] == self.event_feat_dim:
            ef = ef.transpose(1, 2)
        if ef.shape[-1] != self.event_feat_dim:
            return None
        if ef.shape[1] > T:
            ef = ef[:, :T]
        elif ef.shape[1] < T:
            ef = F.pad(ef, (0, 0, 0, T - ef.shape[1]))
        return ef

    def forward(self, feat_norm, event_hidden=None, mask=None, event_feats=None,
                return_aux: bool = False):
        """feat_norm: [B,D,T] 归一化域 mel；event_hidden: [B,C,T] F0-free 条件隐藏。

        mask: [B,1,T]（1=有效帧）。event_feats: [B,T,event_feat_dim] 或 None。
        返回归一化域精化后的 feat_norm（同形状）；return_aux=True 时返回
        (out, {"delta": delta, "gate": gate})，供稳定区/事件区测试或正则使用。
        """
        if event_hidden is None:
            raise ValueError("[MelRefiner] event_hidden 不能为空（禁止退回读 F0-conditioned h2）")
        if feat_norm.shape[-1] != event_hidden.shape[-1]:
            event_hidden = F.interpolate(event_hidden, size=feat_norm.shape[-1], mode="nearest")
        x = torch.cat([feat_norm, event_hidden], dim=1)
        x = F.silu(self.in_proj(x))
        if mask is not None:
            x = x * mask
        for block in self.blocks:
            x = block(x, mask=mask)
        delta = self.out_proj(x)
        gate = None
        if self.event_gate:
            gate_logits = self.gate_conv(event_hidden)             # [B,1,T]
            ef = self._normalize_event_feats(event_feats, gate_logits.shape[-1],
                                             gate_logits.device, gate_logits.dtype)
            if ef is not None:
                gate_logits = gate_logits + self.gate_event(ef.transpose(1, 2))
                gate_logits = gate_logits + self._event_prior(ef)
            gate = torch.sigmoid(gate_logits)                      # [B,1,T]
            gating = self.gate_floor + (1.0 - self.gate_floor) * gate
            delta = delta * gating
        if mask is not None:
            delta = delta * mask
        out = feat_norm + delta
        if return_aux:
            return out, {"delta": delta, "gate": gate}
        return out
