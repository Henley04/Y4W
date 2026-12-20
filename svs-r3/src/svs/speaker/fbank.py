"""Kaldi FBank80 的纯 torch 实现（``torchaudio.compliance.kaldi.fbank`` 的等价替代）。

背景：部署镜像里的 torch 是为 DCU 定制的 build，装不上配套 torchaudio（r3 作业因此
报 ``No module named 'torchaudio'``）。本模块逐行对齐 torchaudio 2.7.1 的 fbank 实现，
参数口径固定为本项目实际使用的那一套（与 3D-Speaker ``FBank(n_mels=80)`` 一致）：

    frame_length=25ms, frame_shift=10ms, snip_edges=True, remove_dc_offset=True,
    preemphasis_coefficient=0.97, window_type=povey, round_to_power_of_two=True,
    low_freq=20, high_freq=Nyquist, use_power=True, use_log_fbank=True,
    use_energy=False, subtract_mean=False, dither=0

输出 ``[T, 80]`` float32；逐频带减均值由 ``backend.extract_fbank_16k`` 负责（与 torchaudio
版本同口径），本模块不做 CMS。
"""
from __future__ import annotations

import math

import torch

# numeric_limits<float>::epsilon()
EPSILON = 1.1920928955078125e-07

FRAME_LENGTH_MS = 25.0
FRAME_SHIFT_MS = 10.0
MILLISECONDS_TO_SECONDS = 0.001
PREEMPHASIS_COEFFICIENT = 0.97
LOW_FREQ = 20.0
HIGH_FREQ = 0.0  # <=0 表示相对 Nyquist 偏移


def _next_power_of_two(x: int) -> int:
    return 1 if x == 0 else 2 ** (x - 1).bit_length()


def _mel_scale(freq: torch.Tensor) -> torch.Tensor:
    return 1127.0 * torch.log(1.0 + freq / 700.0)


def _inverse_mel_scale(mel_freq: torch.Tensor) -> torch.Tensor:
    return 700.0 * (torch.exp(mel_freq / 1127.0) - 1.0)


def _povey_window(window_size: int, device, dtype) -> torch.Tensor:
    # 与 torchaudio 一致：hann(periodic=False) 的 0.85 次幂
    return torch.hann_window(window_size, periodic=False, device=device, dtype=dtype).pow(0.85)


def _get_strided(waveform: torch.Tensor, window_size: int, window_shift: int) -> torch.Tensor:
    """snip_edges=True：只取完整落入波形的帧，返回 [m, window_size]。"""
    num_samples = waveform.size(0)
    if num_samples < window_size:
        return waveform.new_empty((0, 0))
    num_frames = 1 + (num_samples - window_size) // window_shift
    strides = (window_shift * waveform.stride(0), waveform.stride(0))
    return waveform.as_strided((num_frames, window_size), strides)


def _get_mel_banks(num_bins: int, window_length_padded: int, sample_freq: float,
                   low_freq: float = LOW_FREQ, high_freq: float = HIGH_FREQ) -> torch.Tensor:
    """返回 [num_bins, window_length_padded // 2] 的三角 mel 滤波器组（不含 Nyquist 列）。"""
    num_fft_bins = window_length_padded / 2
    nyquist = 0.5 * sample_freq
    if high_freq <= 0.0:
        high_freq += nyquist

    fft_bin_width = sample_freq / window_length_padded
    mel_low_freq = 1127.0 * math.log(1.0 + low_freq / 700.0)
    mel_high_freq = 1127.0 * math.log(1.0 + high_freq / 700.0)
    mel_freq_delta = (mel_high_freq - mel_low_freq) / (num_bins + 1)

    bins_idx = torch.arange(num_bins).unsqueeze(1)
    left_mel = mel_low_freq + bins_idx * mel_freq_delta
    center_mel = mel_low_freq + (bins_idx + 1.0) * mel_freq_delta
    right_mel = mel_low_freq + (bins_idx + 2.0) * mel_freq_delta

    mel = _mel_scale(fft_bin_width * torch.arange(num_fft_bins)).unsqueeze(0)
    up_slope = (mel - left_mel) / (center_mel - left_mel)
    down_slope = (right_mel - mel) / (right_mel - center_mel)
    return torch.max(torch.zeros(1), torch.min(up_slope, down_slope))


def kaldi_fbank(waveform: torch.Tensor, num_mel_bins: int = 80,
                sample_frequency: float = 16000.0, dither: float = 0.0) -> torch.Tensor:
    """单声道波形 [N] 或 [1,N] → Kaldi FBank [T, num_mel_bins]（float32）。

    与 ``torchaudio.compliance.kaldi.fbank(wav, num_mel_bins=80,
    sample_frequency=16000, dither=0)`` 等价（同 op 同顺序，float32 舍入内一致）。
    """
    if not torch.is_tensor(waveform):
        waveform = torch.as_tensor(waveform)
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.dim() != 2 or waveform.shape[0] != 1:
        raise ValueError(f"[speaker.fbank] 期望单声道波形 [N] 或 [1,N]，实际 {tuple(waveform.shape)}")

    wav = waveform[0, :]
    device, dtype = wav.device, wav.dtype
    window_shift = int(sample_frequency * FRAME_SHIFT_MS * MILLISECONDS_TO_SECONDS)
    window_size = int(sample_frequency * FRAME_LENGTH_MS * MILLISECONDS_TO_SECONDS)
    padded_window_size = _next_power_of_two(window_size)
    if len(wav) < window_size:
        raise ValueError(
            f"[speaker.fbank] 波形短于一个分析窗（{len(wav)} < {window_size} samples）")

    frames = _get_strided(wav, window_size, window_shift)
    if frames.numel() == 0:
        raise ValueError("[speaker.fbank] 波形切不出完整帧")

    if dither != 0.0:
        frames = frames + torch.randn(frames.shape, device=device, dtype=dtype) * dither

    # 逐帧去直流
    frames = frames - frames.mean(dim=1, keepdim=True)

    # 预加重：x[j] - 0.97 * x[max(0, j-1)]（首列 replicate padding）
    offset_frames = torch.nn.functional.pad(
        frames.unsqueeze(0), (1, 0), mode="replicate").squeeze(0)
    frames = frames - PREEMPHASIS_COEFFICIENT * offset_frames[:, :-1]

    frames = frames * _povey_window(window_size, device, dtype).unsqueeze(0)

    if padded_window_size != window_size:
        frames = torch.nn.functional.pad(
            frames.unsqueeze(0), (0, padded_window_size - window_size),
            mode="constant", value=0).squeeze(0)

    spectrum = torch.fft.rfft(frames).abs().pow(2.0)

    mel_banks = _get_mel_banks(num_mel_bins, padded_window_size, sample_frequency)
    mel_banks = mel_banks.to(device=device, dtype=dtype)
    mel_banks = torch.nn.functional.pad(mel_banks, (0, 1), mode="constant", value=0)

    mel_energies = torch.mm(spectrum, mel_banks.t())
    epsilon = torch.tensor(EPSILON, device=device, dtype=dtype)
    return torch.max(mel_energies, epsilon).log()
