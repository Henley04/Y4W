"""音色模块（专家第二轮最优解：冻结编码器 + 原型库 + 低秩残差 Adapter）。

核心思想（EXPERT_IMPROVEMENT_PLAN.md）：
- 冻结的成熟预训练身份编码器输出 256 维全局身份（多参考加权聚合）；
- 音素条件原型库保存「该歌手相对一般发音的差异」，缺失时按置信度回退到全局预测；
- TimbreAdapter 只学习低秩音色残差 ΔM = B·a_t，且对基础歌手结构恒等：
  spk == base_spk 时 A(h, spk) - A(h, base_spk) ≡ 0（不依赖零初始化）。
- 强度 λ ∈ [0,1] 提供连续音色插值（0=基础音色，1=目标音色）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def aggregate_reference_embeddings(embs: torch.Tensor, weights: torch.Tensor | None = None):
    """多参考音色聚合：逐段 L2 归一化后按质量权重平均，再 L2 归一化。

    embs: [B, R, D] 或 [R, D]；weights: [B, R] / [R]（可选，非负）。
    专家建议：3~5 段 3~8 秒、不同歌词/音区、相对干净的参考优于单一长参考。
    """
    single = embs.dim() == 2
    if single:
        embs = embs.unsqueeze(0)
    e = F.normalize(embs, p=2, dim=-1)
    if weights is None:
        w = torch.ones(e.shape[:2], device=e.device, dtype=e.dtype)
    else:
        w = weights.to(device=e.device, dtype=e.dtype)
        if w.dim() == 1:
            w = w.unsqueeze(0).expand(e.shape[0], -1)
        w = w.clamp_min(0.0)
    denom = w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    out = (e * w.unsqueeze(-1)).sum(dim=1) / denom
    out = F.normalize(out, p=2, dim=-1)
    return out.squeeze(0) if single else out


class TimbrePrototypeBank(nn.Module):
    """音素组 × 音区 的音色差异原型库 + 置信度回退。

    prototypes: [G, R, D]（建议存「目标 − 基础条件统计」的残差，提取时去音高/能量基线）
    confidence: [G, R] ∈ [0,1]；查询时 P_eff = c*P + (1-c)*global_pred。
    """

    def __init__(self, n_groups: int = 12, n_registers: int = 3, feat_dim: int = 48):
        super().__init__()
        self.n_groups = int(n_groups)
        self.n_registers = int(n_registers)
        self.feat_dim = int(feat_dim)
        self.register_buffer("prototypes", torch.zeros(n_groups, n_registers, feat_dim))
        self.register_buffer("confidence", torch.zeros(n_groups, n_registers))

    @torch.no_grad()
    def set_prototypes(self, prototypes: torch.Tensor, confidence: torch.Tensor | None = None):
        assert prototypes.shape == self.prototypes.shape, \
            f"prototype 形状须为 {tuple(self.prototypes.shape)}，实际 {tuple(prototypes.shape)}"
        self.prototypes.copy_(prototypes.to(self.prototypes))
        if confidence is None:
            self.confidence.fill_(1.0)
        else:
            assert confidence.shape == self.confidence.shape
            self.confidence.copy_(confidence.to(self.confidence).clamp(0.0, 1.0))

    def query(self, group_ids: torch.Tensor, register_ids: torch.Tensor,
              global_pred: torch.Tensor):
        """group_ids/register_ids: [B,T] long；global_pred: [B,T,D] 或 [B,D]。

        返回 (blended, conf)：形状与 global_pred 相同 / [B,T]。
        没有原型（confidence 全 0）时严格回退 global_pred（不改变结果）。
        """
        if global_pred.dim() == 2:
            global_pred = global_pred.unsqueeze(1)
            squeeze = True
        else:
            squeeze = False
        B, T, D = global_pred.shape
        gi = group_ids.clamp(0, self.n_groups - 1).long()
        ri = register_ids.clamp(0, self.n_registers - 1).long()
        raw_proto = self.prototypes[gi, ri]                   # [B,T,D]
        finite = torch.isfinite(raw_proto).all(dim=-1)
        proto = torch.nan_to_num(raw_proto, nan=0.0, posinf=0.0, neginf=0.0)
        conf = self.confidence[gi, ri].to(global_pred.dtype)  # [B,T]
        conf = conf * finite.to(conf.dtype)
        g = global_pred.to(proto.dtype)
        mixed = conf.unsqueeze(-1) * proto + (1.0 - conf.unsqueeze(-1)) * g
        return (mixed.squeeze(1), conf.squeeze(1)) if squeeze else (mixed, conf)


class TimbreAdapter(nn.Module):
    """低秩音色残差 Adapter（专家最优解：0.2–1 M 参数预算内的轻量模块）。

    - 全局身份经小 MLP 得到 K 维系数；低秩基 B ∈ R^{D×K} 映射到声学残差；
    - 逐帧门控由解码器隐层 h 预测（零初始化 → 训练起点零调制）；
    - 基础歌手结构恒等：输入 spk 与 base_spk 相同时系数差为 0 → 残差逐位为 0；
    - 强度 strength λ 线性缩放（λ=0 恒等，λ=1 目标音色）。
    """

    def __init__(self, feat_dim: int, spk_dim: int, in_dim: int,
                 hidden: int = 96, rank: int = 32):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.rank = int(rank)
        self.coeff = nn.Sequential(
            nn.Linear(spk_dim, hidden), nn.SiLU(), nn.Linear(hidden, rank))
        self.gate = nn.Conv1d(in_dim, rank, kernel_size=1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.basis = nn.Parameter(torch.randn(feat_dim, rank) * 0.01)

    def forward(self, hidden: torch.Tensor, spk_emb: torch.Tensor,
                base_spk_emb: torch.Tensor | None = None, strength: float = 1.0):
        """hidden [B,in_dim,T]；spk/base_spk [B,spk_dim]；返回 ΔM [B,feat_dim,T]。"""
        if float(strength) == 0.0:
            return hidden.new_zeros(hidden.shape[0], self.feat_dim, hidden.shape[-1])
        if base_spk_emb is None:
            base_spk_emb = torch.zeros_like(spk_emb)
        # 结构恒等：两个分支使用同一 coeff 网络并相减
        z = self.coeff(spk_emb) - self.coeff(base_spk_emb)      # [B,K]
        g = self.gate(hidden)                                   # [B,K,T]
        a = z.unsqueeze(-1) * g                                 # [B,K,T]
        delta = torch.einsum("dk,bkt->bdt", self.basis, a)      # [B,D,T]
        return delta * float(strength)


def multi_reference_weight(voiced_ratio: torch.Tensor, quality: torch.Tensor | None = None):
    """参考段质量权重：有声占比 × 可选质量分（专家建议按有声/干声/离群度加权）。"""
    w = voiced_ratio.float().clamp(0.0, 1.0)
    if quality is not None:
        w = w * quality.float().clamp_min(0.0)
    return w
