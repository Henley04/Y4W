"""自监督说话人/音色编码器（FINAL_PLAN §2，zero-shot 优先）。

替换旧的统计池化占位 `ReferenceEncoder`（mel mean+std → Linear(160→64)，~10K 参数）。
本模块实现 ECAPA-TDNN 风格的轻量骨干：多层 Conv1d + 通道注意力 + 统计池化
(mean/std) → 线性投影到 spk_dim（方案拍板 256）→ L2 归一化，供 cosine/ABX 与
解码器 FiLM 注入。编码器训练期解冻微调（01d_train_speaker.py），部署期冻结导出，
保证 zero-shot 泛化（不 memorize 训练歌手）。

设计要点：
- 输入 ref_mel [B, n_mels, T]，T 可变（01 落 16 帧整句池化，也可喂更长参考）；
- 输出 [B, spk_dim] L2 归一化，逐维 cosine 可直接算相似度；
- ``load_pretrained`` 可选从 WeSpeaker/CAM++/ECAPA 导出的 state_dict 初始化：
  键名/形状匹配才加载，其余告警跳过（不强依赖外部权重，离线可跑）；
- 训练目标（AAM-softmax + SupCon + EMA 自蒸馏）在 01d_train_speaker.py。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfSupervisedSpeakerEncoder(nn.Module):
    """ECAPA 风格音色编码器：ref_mel → L2 归一化 speaker embedding。"""

    def __init__(self, cfg, n_mels: int):
        super().__init__()
        m = getattr(cfg, "model", None)
        self.spk_dim = int(getattr(m, "spk_dim", 256)) if m is not None else 256
        ch = int(getattr(m, "spk_enc_channels", 128)) if m is not None else 128
        # 逐层 Conv1d + BN + SiLU；通道数翻倍，最后统一到 ch。
        self.blocks = nn.ModuleList()
        in_ch = n_mels
        for out_ch in (ch, ch, ch * 2):
            self.blocks.append(nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 5, padding=2, bias=False),
                nn.BatchNorm1d(out_ch), nn.SiLU(),
            ))
            in_ch = out_ch
        # 通道注意力（SE）：压缩-激励，强调说话人区分性频段。
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Conv1d(ch * 2, ch * 2 // 8, 1),
            nn.SiLU(), nn.Conv1d(ch * 2 // 8, ch * 2, 1), nn.Sigmoid())
        # 统计池化：mean + std → 2*(2ch) → spk_dim
        # 用 LayerNorm 而非 BatchNorm1d：speaker embedding 投影在 B=1（单参考推理/
        # 自监督单样本训练）时 BatchNorm 只有 1 个值会崩，LayerNorm 对批大小稳健。
        self.proj = nn.Sequential(
            nn.Linear(ch * 2 * 2, self.spk_dim), nn.LayerNorm(self.spk_dim))

    def forward(self, ref_mel):
        """ref_mel [B, n_mels, T] → [B, spk_dim] L2 归一化 embedding。"""
        h = ref_mel
        for block in self.blocks:
            h = block(h)
        w = self.se(h)
        h = h * w
        mean = h.mean(dim=-1)
        std = h.std(dim=-1, unbiased=False)
        emb = self.proj(torch.cat([mean, std], dim=-1))
        return F.normalize(emb, p=2, dim=-1)

    def load_pretrained(self, path, strict=False):
        """从外部说话人模型 state_dict 初始化；只加载键名/形状匹配项，其余告警跳过。

        返回 dict(loaded, skipped, total)。无外部权重时可从零训练（01d）。
        """
        import warnings
        # 第八轮 F18（P3）：这是唯一加载「外部说话人权重」的入口（可能来自第三方），
        # 用 weights_only=True 阻止 checkpoint 内 pickle 任意代码执行；state_dict
        # 一般是纯张量，安全。本项目自产 checkpoint 含元数据 dict 的入口（load_ckpt）
        # 保持 False，因需读 payload["model"] 等非张量字段。
        sd = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        # 兼容 WeSpeaker 的 "encoder." 前缀
        sd = {k[len("encoder."):] if k.startswith("encoder.") else k: v
              for k, v in sd.items()}
        own = self.state_dict()
        loaded, skipped = 0, 0
        for k, v in sd.items():
            if k in own and own[k].shape == v.shape:
                own[k] = v
                loaded += 1
            else:
                skipped += 1
        self.load_state_dict(own, strict=True)   # own 是全套自身键，strict 安全
        if skipped:
            warnings.warn(f"[speaker_encoder] 预训练 {skipped} 个键未匹配/形状不符，已跳过"
                          f"（加载 {loaded}/{len(own)}），未匹配的层保持初始化")
        return {"loaded": loaded, "skipped": skipped, "total": len(own)}


def aam_softmax_loss(emb, labels, weight, scale=30.0, margin=0.2):
    """ArcFace/AAM-softmax：伪歌手标签上的角度间隔分类损失（01d 用）。"""
    cos = F.linear(F.normalize(emb, p=2, dim=-1), F.normalize(weight, p=2, dim=-1))
    cos = cos.clamp(-1, 1)
    sin = torch.sqrt(torch.clamp(1.0 - cos * cos, min=1e-6))
    import math
    cos_m = math.cos(margin)
    sin_m = math.sin(margin)
    phi = cos * cos_m - sin * sin_m
    onehot = F.one_hot(labels, num_classes=weight.shape[0]).to(emb.dtype)
    logits = scale * torch.where(onehot.bool(), phi, cos)
    return F.cross_entropy(logits, labels)


def supcon_loss(emb, labels, temperature=0.1):
    """监督对比（SupCon）：同标签为正样本、异标签为负样本（01d 用）。"""
    emb = F.normalize(emb, p=2, dim=-1)
    sim = emb @ emb.T / temperature
    labels = labels.reshape(-1)
    pos = (labels[:, None] == labels[None, :]).float()
    eye = torch.eye(len(labels), device=emb.device)
    pos = pos * (1.0 - eye)                     # 排除自己
    neg = 1.0 - pos - eye
    if pos.sum() < 1:
        return emb.sum() * 0.0
    exp = torch.exp(sim - sim.max(dim=1, keepdim=True).values.detach())
    pos_sum = (exp * pos).sum(dim=1)
    denom = (exp * (pos + neg)).sum(dim=1).clamp_min(1e-8)
    # 审查 P1-3：pos.sum()<1 只挡「整批无正样本」；singleton 簇的 anchor 行
    # pos_sum=0 → log(0)=-inf → 整个 loss=inf。聚类伪标签必然产生 singleton，
    # 一旦接真实多样本批就 NaN。按标准 SupCon 屏蔽无正样本的 anchor 行。
    has_pos = pos.sum(dim=1) > 0
    if not bool(has_pos.any()):
        return emb.sum() * 0.0
    per_anchor = -torch.log(pos_sum[has_pos] / denom[has_pos].clamp_min(1e-8))
    return per_anchor.mean()
