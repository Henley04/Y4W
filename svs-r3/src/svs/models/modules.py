"""基础网络模块：卷积、残差块、FiLM、Transformer 编码层、梯度反转 GRL。"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNorm(nn.Module):
    """1D 卷积 + 权重归一化；默认 SiLU，act=False 时为无界线性输出。

    批1 P0-1：声学解码器的输出头（low_feat/high_feat/upsample.conv）必须 act=False。
    SiLU 全局下界 -0.278，两层相加下界 -0.557，而 log-mel(dB) 目标在 [-140,-1.8]，
    两个值域不相交——带 SiLU 的输出头在数学上无法拟合 dB 目标。输出头去激活后
    可输出任意实数，内部改用归一化域预测（见 AcousticDecoder）。
    """

    def __init__(self, in_ch, out_ch, kernel=5, dilation=1, causal=False, act=True):
        super().__init__()
        pad = dilation * (kernel - 1)
        self.left_pad = pad if causal else pad // 2
        self.right_pad = 0 if causal else pad - pad // 2
        self.act = bool(act)
        self.conv = nn.utils.weight_norm(
            nn.Conv1d(in_ch, out_ch, kernel, padding=0, dilation=dilation)
        )

    def forward(self, x, mask=None):
        if self.left_pad:
            x = F.pad(x, (self.left_pad, self.right_pad))
        y = self.conv(x)
        if self.act:
            y = F.silu(y)
        # 2026-12-17 padding 隔离：mask [B,1,T] 1=有效帧。有效区末尾之后的帧输出强制 0，
        # 使变长 batch 中短样本的尾部卷积上下文与「单样本推理时的零 padding」逐位一致。
        # mask=None 时行为与旧实现完全一致。
        if mask is not None:
            y = y * mask
        return y


class ResBlock1D(nn.Module):
    """两个膨胀卷积构成的残差块，可选 FiLM 条件注入。"""

    def __init__(self, channels, kernel=5, dilations=(1, 3), dropout=0.0, film_dim=None):
        super().__init__()
        self.convs = nn.ModuleList(
            [ConvNorm(channels, channels, kernel, d) for d in dilations]
        )
        self.dropout = nn.Dropout(dropout)
        self.film = None
        if film_dim is not None:
            self.film = FiLM(film_dim, channels)

    def forward(self, x, cond=None, film_gb=None, mask=None):
        y = x
        # 专家轮次（Round 1 静态条件编译）：同一 block 的多个卷积复用一次 FiLM MLP
        # 计算（cond 为全局歌手向量时尤其明显）；跨 render 复用见 compile_singer。
        gb = film_gb
        if self.film is not None and cond is not None and gb is None:
            gb = self.film.precompute(cond)
        for conv in self.convs:
            y = conv(y, mask=mask)
            if self.film is not None and (cond is not None or gb is not None):
                y = self.film(y, cond=cond, gamma_beta=gb)
                if mask is not None:
                    y = y * mask   # FiLM 的 beta 偏置不得重新污染 padding 帧
            y = self.dropout(y)
        return x + 0.5 * y


class FiLM(nn.Module):
    """特征级线性调制（审查 P3 第五轮：契约显式化）。

    允许形状：
    - x: ``[B, F, T]``（特征通道在前、时间在后）；
    - cond: ``[B, C]``（全局调制，沿 T 广播）或 ``[B, C, T]``（逐帧调制）；
      ``[B, C, 1]`` 视为单帧条件，显式 expand 到 x 的 T（等价全局调制）。

    cond 维度不是 2/3、batch 与 x 不符时直接报错，绝不静默 reshape；
    C 维须等于构造时的 ``cond_dim``（由 Linear 自行校验）。
    """

    def __init__(self, cond_dim, feature_dim):
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.mlp = nn.Linear(cond_dim, feature_dim * 2)

    def precompute(self, cond):
        """预计算 FiLM 参数 (gamma_beta)（专家 Round 1 静态音色编译）。

        对全局静态 cond [B,C]，同一歌手/同一段渲染期间可只算一次并在多个卷积/
        多次渲染间复用；cond 为 [B,C,T] 时仍按帧计算。
        """
        if cond is None:
            raise ValueError("FiLM.precompute 需要 cond")
        if cond.dim() not in (2, 3):
            raise ValueError(f"FiLM cond 必须是 [B,C] 或 [B,C,T]，实际 {tuple(cond.shape)}")
        if cond.dim() == 2:
            return self.mlp(cond).unsqueeze(-1)                        # [B, 2F, 1]
        return self.mlp(cond.transpose(1, 2)).transpose(1, 2)          # [B, 2F, T]

    def forward(self, x, cond=None, gamma_beta=None):
        # x: [B, F, T]; cond 为 [B, C]（全局）或 [B, C, T]（逐帧）
        if gamma_beta is None:
            if cond is None:
                raise ValueError("FiLM 需要 cond 或 gamma_beta")
            if cond.shape[0] != x.shape[0]:
                raise ValueError(f"FiLM batch 不一致：x={tuple(x.shape)} cond={tuple(cond.shape)}")
            gamma_beta = self.precompute(cond)
            if cond.dim() == 3 and gamma_beta.shape[-1] == 1 and x.shape[-1] != 1:
                gamma_beta = gamma_beta.expand(-1, -1, x.shape[-1])
        elif gamma_beta.shape[0] != x.shape[0]:
            raise ValueError(f"FiLM batch 不一致：x={tuple(x.shape)} gamma_beta={tuple(gamma_beta.shape)}")
        if gamma_beta.shape[-1] == 1 and x.shape[-1] != 1:
            gamma_beta = gamma_beta.expand(-1, -1, x.shape[-1])
        gamma, beta = gamma_beta.chunk(2, dim=1)
        return x * gamma + beta


class TransformerEncoderLayer(nn.Module):
    """预归一化 Transformer 编码层（支持局部双向 Attention + 相对位置偏置）。

    2026-12-17 第四轮专家建议（架构定型）：
    - attention_type=local_bidirectional 时，每个 query 只关注 ±local_radius 内的
      key（双向、无全局 token），避免局部编辑经全局隐式依赖传播到整句；
    - 相对位置偏置 rel_pos_bias[distance, head] 可学习（距离 ∈[-R,R]），不依赖绝对
      音素序号；local_radius=None 保持旧的全注意力行为与权重键；
    - 仅加带状 mask 不保证底层密集矩阵乘的 FLOPs 真正降为 O(LR)；采用主因是
      编辑局部性/未来增量渲染/降低对整句隐式上下文的依赖，而非宣称加速。
    """

    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1,
                 local_radius=None, use_rel_pos=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.drop = nn.Dropout(dropout)
        self.nhead = int(nhead)
        self.local_radius = int(local_radius) if local_radius and int(local_radius) > 0 else None
        self.use_rel_pos = bool(use_rel_pos and self.local_radius is not None)
        if self.use_rel_pos:
            # 距离 j-i ∈ [-R, R] -> 2R+1 个相对位置偏置，逐头可学习；零初始化保持初始恒等。
            self.rel_pos_bias = nn.Parameter(
                torch.zeros(2 * self.local_radius + 1, self.nhead))

    def _local_attn_mask(self, h: torch.Tensor, key_padding_mask):
        """构造 [B*H, L, L] float 掩码：局部窗 + 相对位置偏置；禁用项填极小值。"""
        B, L, _ = h.shape
        dev, dt = h.device, h.dtype
        idx = torch.arange(L, device=dev)
        dist = idx[None, :] - idx[:, None]                 # [q, k] -> k - q
        allowed = dist.abs() <= self.local_radius         # [L, L]
        allowed = allowed.unsqueeze(0).expand(B, -1, -1)
        if key_padding_mask is not None:
            kp = key_padding_mask.to(device=dev, dtype=torch.bool)   # True=padding
            allowed = allowed & (~kp).unsqueeze(1)
            # 防止 padding 查询行在当前窗内无任何合法 key（softmax 全 -inf -> NaN）；
            # 这类行输出随后续 padding mask 丢弃，允许其自注意力占位即可。
            row_any = allowed.any(dim=-1)
            diag = torch.eye(L, device=dev, dtype=torch.bool).unsqueeze(0)
            allowed = allowed | (diag & (~row_any).unsqueeze(-1))
        if self.use_rel_pos:
            ridx = (dist.clamp(-self.local_radius, self.local_radius)
                    + self.local_radius)                  # [L,L]
            bias = self.rel_pos_bias[ridx].permute(2, 0, 1)  # [H,L,L]
            bias = bias.unsqueeze(0).expand(B, -1, -1, -1)   # [B,H,L,L]
        else:
            bias = torch.zeros(B, self.nhead, L, L, device=dev, dtype=dt)
        neg = -1e9 if dt in (torch.float32, torch.float64) else -1e4
        bias = bias.masked_fill(~allowed.unsqueeze(1), float(neg))
        return bias.reshape(B * self.nhead, L, L)

    def forward(self, x, key_padding_mask=None):
        h = self.norm1(x)
        if self.local_radius is not None:
            attn_mask = self._local_attn_mask(h, key_padding_mask)
            # 局部掩码已包含 key_padding_mask 语义，不再重复传 key_padding_mask
            # （否则 padding 查询行的占位对角线会被再次屏蔽成全 -inf）。
            attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask,
                                    key_padding_mask=None, need_weights=False)
        else:
            # 专家 Round 1：need_weights=False 让 PyTorch MultiheadAttention 走 SDPA/
            # 快速路径（不返回注意力矩阵；权重键与模型定义完全不变）。
            attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask,
                                    need_weights=False)
        x = x + self.drop(attn_out)
        h = self.norm2(x)
        return x + self.drop(self.ffn(h))


class GradientReversal(torch.autograd.Function):
    """DANN 梯度反转层：前向恒等，反向乘以 -alpha。"""

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


def grad_reverse(x, alpha=0.1):
    return GradientReversal.apply(x, alpha)


class Upsample1D(nn.Module):
    """最近邻上采样 + 卷积平滑；factor 必须与 hop/帧率比一致。

    act=False 时内部卷积无激活（声学输出上采样路径，避免 SiLU 值域截断）。
    """

    def __init__(self, in_ch, out_ch, factor, kernel=5, act=True):
        super().__init__()
        self.factor = factor
        self.conv = ConvNorm(in_ch, out_ch, kernel, act=act)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.factor, mode="nearest")
        return self.conv(x)


def f0_to_semitone(f0: torch.Tensor, ref: float = 440.0) -> torch.Tensor:
    """F0(Hz) -> MIDI 半音数；f0<=0 视为无声。

    审查 P2-8：`ref` 是 A4 参考调音频率（Hz，默认 440），此前签名有但从未使用。
    ref=440 时逐位等价于旧实现（69 + 12*log2(f/440)）；改成 432 等历史调音
    会真实平移半音曲线。注意这个语义下输出仍是 MIDI 半音（A4=69），只是
    参考频率可变——避免用「MIDI 零点」当 ref 时数学上被抵消而形同虚设。
    """
    eps = 1e-6
    valid = f0 > 0
    semitone = 69.0 + 12.0 * torch.log2(f0.clamp_min(eps) / float(ref))
    return torch.where(valid, semitone, torch.zeros_like(semitone))


def length_to_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """lengths [B] -> mask [B, T] (True 表示 padding)。"""
    idx = torch.arange(max_len, device=lengths.device)[None, :]
    return idx >= lengths[:, None]
