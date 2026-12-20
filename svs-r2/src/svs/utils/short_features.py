"""短时辅助声学特征（专家建议 2026-12-16：补偿 42.67ms 分析窗对短瞬态的抹平）。

第一版直接从 200Hz 80 维 log-mel(dB) 计算 5 维代理目标（无需额外离线特征）：
- 分带能量 3 维：低/中/高频带的线性功率均值（dB/10 归一）；
- 短窗 RMS 1 维：全带线性功率均值（dB/10 归一）；
- 正向谱通量 1 维：相邻帧幅度的正向变化均值 / 平均幅度（O(1)）。
训练时声学解码器用轻量辅助头预测；推理不需要该头（可丢弃）。
"""
from __future__ import annotations

import torch


def short_time_targets(mel_db: torch.Tensor) -> torch.Tensor:
    """mel_db [B,D,T] dB -> targets [B,5,T]（O(1) 量级）。

    通道顺序：[band_low, band_mid, band_high, rms_db_scaled, flux_rel]。
    """
    if mel_db.dim() != 3:
        raise ValueError(f"mel_db 须为 [B,D,T]，实际 {tuple(mel_db.shape)}")
    B, D, T = mel_db.shape
    power = torch.pow(10.0, mel_db.clamp(-200.0, 50.0) / 10.0)
    k = max(1, D // 3)
    bands = [
        power[:, :k, :],
        power[:, k:min(2 * k, D), :],
        power[:, min(2 * k, D):, :],
    ]
    band_db = [10.0 * torch.log10(b.mean(dim=1, keepdim=True).clamp_min(1e-12)) / 10.0
               for b in bands]
    rms = 10.0 * torch.log10(power.mean(dim=1, keepdim=True).clamp_min(1e-12)) / 10.0
    mag = power.clamp_min(0.0).sqrt()
    pos_flux = (mag[..., 1:] - mag[..., :-1]).clamp_min(0.0).mean(dim=1, keepdim=True)
    flux = torch.zeros(B, 1, T, device=mel_db.device, dtype=mel_db.dtype)
    if T > 1:
        mag_mean = mag.mean(dim=1, keepdim=True)[..., :-1]
        rel = pos_flux / (mag_mean + 1e-6)
        flux[..., 1:] = rel
    return torch.cat(band_db + [rms, flux], dim=1)         # [B,5,T]
