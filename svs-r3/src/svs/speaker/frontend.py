"""参考音频读取与多相重采样（冻结身份编码器前端）。

输入支持 16 / 22.05 / 24 / 32 / 44.1 / 48 / 88.2 / 96 kHz，PCM16/24/float32 统一由
soundfile 解码为 float32 单声道；降采样统一走带 Kaiser 窗抗混叠的 ``resample_poly``。
禁止在身份提取前默认执行 pitch correction / formant shift / 强降噪 / 动态压缩 /
强响度归一化 / 声码器重建等会改变身份特征的预处理。
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.signal import resample_poly

TARGET_SR = 16000


def load_mono(path: str, channel: int = 0):
    """读取音频并取单声道（原始采样率）。返回 (float32 mono, sr)。"""
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.ndim != 2 or audio.shape[1] == 0:
        raise ValueError(f"[speaker.frontend] 音频格式异常: {path}")
    if not 0 <= int(channel) < audio.shape[1]:
        raise ValueError(f"[speaker.frontend] channel={channel} 超出声道数 {audio.shape[1]}: {path}")
    x = np.ascontiguousarray(audio[:, int(channel)], dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"[speaker.frontend] 音频含 NaN/Inf: {path}")
    if int(sr) <= 0:
        raise ValueError(f"[speaker.frontend] 采样率非法: {sr}")
    return x, int(sr)


def resample_reference(x, source_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """多相抗混叠重采样到目标采样率；同采样率时原样返回 float32。"""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if not np.isfinite(x).all():
        raise ValueError("[speaker.frontend] 重采样输入含 NaN/Inf")
    if int(source_sr) <= 0 or int(target_sr) <= 0:
        raise ValueError(f"[speaker.frontend] 采样率非法: {source_sr}->{target_sr}")
    if int(source_sr) == int(target_sr):
        return np.ascontiguousarray(x, dtype=np.float32)
    g = math.gcd(int(source_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(source_sr) // g
    y = resample_poly(
        x.astype(np.float64),
        up=up,
        down=down,
        window=("kaiser", 10.0),
        padtype="line",
    )
    if not np.isfinite(y).all():
        raise ValueError("[speaker.frontend] 重采样输出含 NaN/Inf")
    return np.ascontiguousarray(y, dtype=np.float32)


def load_reference_16k(path: str, channel: int = 0) -> torch.Tensor:
    """读取参考音频并重采样到 16 kHz → [N] float32 tensor。"""
    x, sr = load_mono(path, channel=channel)
    y = resample_reference(x, sr, TARGET_SR)
    return torch.from_numpy(y)
