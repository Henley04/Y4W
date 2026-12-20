"""音频工具：mel 提取、多分辨率 STFT 损失、分块直接拼接、写盘。"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

try:
    import torchaudio
    _HAS_TA = True
except Exception:
    _HAS_TA = False


def _mel_config_key(cfg):
    """cfg 不可 hash，抽出真正决定 filterbank 的 mel 参数元组做缓存键。"""
    a = cfg.audio
    return (int(a.sample_rate), int(a.n_fft), int(a.win_length), int(a.hop_length),
            float(a.mel_fmin), float(a.mel_fmax), int(a.n_mels))


@lru_cache(maxsize=8)
def _highpass_fir(sr, device, dtype=torch.float32):
    """审查 P1-7：与 vendored `low_cut_filter` 同口径的 255-tap FIR 高通核。

    01 提取的 acoustic 目标先过 70Hz 高通；07 的 mel 损失若不过高通，目标域含
    <70Hz 内容而输入域没有，原则性失配。vendored = firwin(255,70/(sr//2),
    pass_zero=False) + scipy.lfilter(fil,1,x)。torch conv1d 做互相关，
    故核 flip 后 padding='same' 与 lfilter 的因果 FIR 卷积等价。
    """
    from scipy.signal import firwin
    taps = firwin(255, 70.0 / (sr // 2), pass_zero=False)
    k = torch.as_tensor(taps, dtype=torch.float32).view(1, 1, -1)
    return k.to(device=device, dtype=dtype)   # FIR 对称，flip 等价

_HIGHPASS_TAPS = 255


def highpass_wav(x, sr, device=None):
    """torch 版 vendored 70Hz 高通（可导），输入 [T] 或 [B,T] -> 同形状。

    因果卷积：左填 K-1 个零（`padding=K-1`），取前 T 个输出，等价于
    scipy `lfilter(fil,1,x)`（实测 max|Δ|≈2e-6）。`padding='same'` 是居中对齐，
    与 lfilter 差 127 采样相位，会让 mel(dB) 全错，严禁用它。
    """
    dev = device or x.device
    fir = _highpass_fir(int(sr), dev, torch.float32)
    y = x.float()
    if y.dim() == 1:
        y = y.view(1, 1, -1)
        return F.conv1d(y, fir, padding=_HIGHPASS_TAPS - 1).squeeze(0).squeeze(0)[:x.shape[-1]]
    out = F.conv1d(y.unsqueeze(1), fir, padding=_HIGHPASS_TAPS - 1).squeeze(1)
    return out[..., :x.shape[-1]]


def _hz_to_mel_htk(f):
    return 2595.0 * torch.log10(1.0 + f / 700.0)


def _mel_to_hz_htk(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _htk_mel_fb(sr, n_fft, n_mels, f_min, f_max):
    """HTK mel 滤波器组（norm=None，无 slaney 面积归一化），逐位对齐
    torchaudio.functional.melscale_fbanks(mel_scale="htk", norm=None)。
    返回 [n_freqs, n_mels]（频率维在前，与 torchaudio 一致）。"""
    all_freqs = torch.linspace(0, sr // 2, n_fft // 2 + 1, dtype=torch.float64)
    m_min = _hz_to_mel_htk(torch.tensor(float(f_min), dtype=torch.float64))
    m_max = _hz_to_mel_htk(torch.tensor(float(f_max), dtype=torch.float64))
    m_pts = torch.linspace(m_min, m_max, n_mels + 2, dtype=torch.float64)
    f_pts = _mel_to_hz_htk(m_pts)
    fb = torch.zeros(n_fft // 2 + 1, n_mels, dtype=torch.float64)
    for i in range(n_mels):
        left, center, right = f_pts[i], f_pts[i + 1], f_pts[i + 2]
        up = (all_freqs - left) / max(float(center - left), 1e-10)
        down = (right - all_freqs) / max(float(right - center), 1e-10)
        fb[:, i] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb.float()


class _PureTorchMel:
    """无 torchaudio 时的纯 torch MelSpectrogram，语义 1:1 对齐本仓库实际使用的
    torchaudio 配置：power=1.0, normalized=True, norm=None, mel_scale=htk,
    center=True, pad_mode="reflect"。输出 [B, n_mels, T']，与 torchaudio 版本
    同一 config 下仅在 float 舍入内一致（训练/提取全程走同一实现，自洽）。"""

    def __init__(self, sr, n_fft, win_length, hop_length, f_min, f_max, n_mels):
        self.n_fft, self.win_length, self.hop_length = int(n_fft), int(win_length), int(hop_length)
        self.window = torch.hann_window(self.win_length, dtype=torch.float32)
        self.fb = _htk_mel_fb(sr, self.n_fft, n_mels, f_min, f_max)

    def to(self, device=None, dtype=None):
        self.window = self.window.to(device=device, dtype=dtype)
        self.fb = self.fb.to(device=device, dtype=dtype)
        return self

    def __call__(self, wav):
        x = wav if wav.dim() == 2 else wav.view(1, -1)
        # torchaudio.functional.spectrogram 的语义：torch.stft(normalized=False)
        # 之后再除以 window 的 L2 范数（与 torch.stft(normalized=True) 的
        # |sum(window)| 归一化不同，hann 长度 1024 时相差 32 倍）。
        spec = torch.stft(x, self.n_fft, hop_length=self.hop_length,
                          win_length=self.win_length, window=self.window,
                          center=True, pad_mode="reflect", normalized=False,
                          return_complex=True)                       # [B, F, T']
        spec = spec.abs() / self.window.pow(2).sum().sqrt()          # power=1.0
        return (spec.transpose(1, 2) @ self.fb).transpose(1, 2)      # [B, n_mels, T']


@lru_cache(maxsize=16)
def _cached_pure_mel(key, device, dtype):
    sr, n_fft, win_length, hop_length, f_min, f_max, n_mels = key
    return _PureTorchMel(sr, n_fft, win_length, hop_length, f_min, f_max, n_mels).to(
        device=device, dtype=dtype)


@lru_cache(maxsize=16)
def _cached_mel_transform(key, device, dtype):
    sr, n_fft, win_length, hop_length, f_min, f_max, n_mels = key
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        f_min=f_min,
        f_max=f_max,
        n_mels=n_mels,
        power=1.0,
        normalized=True,
    )
    # window / mel filterbank 都是 CPU buffer；按输入 device/dtype 适配一次，
    # 避免 CUDA 输入触发 torch.stft 的 device 不匹配，且缓存后不再每步重建 filterbank。
    return transform.to(device=device, dtype=dtype)


def _mel_transform_for(wav: torch.Tensor, cfg):
    if not _HAS_TA:
        # 部署环境（HIP 镜像/DCU 队列）装不了与本项目 torch 配套的 torchaudio 时，
        # 用纯 torch 兜底（语义与 torchaudio 配置一致，见 _PureTorchMel）。
        return _cached_pure_mel(_mel_config_key(cfg), wav.device, torch.float32)
    # mel 损失固定 fp32：AMP 下 y_hat 可能是 fp16/bf16，而 stft（CPU 的 MKL / GPU 的
    # CuFFT）都不支持半精度；官方 SiFiGAN 同样用 fp32 算 mel loss。device 仍跟随输入，
    # dtype 固定 float32，配合 lru_cache 避免每步重建 filterbank。
    return _cached_mel_transform(_mel_config_key(cfg), wav.device, torch.float32)


def make_mel_transform(cfg):
    """兼容旧接口：返回 CPU/float32 的 mel transform（同样走缓存）。"""
    if not _HAS_TA:
        return _cached_pure_mel(_mel_config_key(cfg), torch.device("cpu"), torch.float32)
    return _cached_mel_transform(_mel_config_key(cfg), torch.device("cpu"), torch.float32)


def wav_to_mel(wav: torch.Tensor, cfg) -> torch.Tensor:
    # 关掉 autocast，避免外层 AMP 再把 stft 降级成半精度（见 _mel_transform_for）。
    with torch.autocast(device_type=wav.device.type, enabled=False):
        mel = _mel_transform_for(wav, cfg)(wav.float())
        return torch.log(mel.clamp_min(1e-5))


def stft_loss(y_hat, y, fft_sizes=(1024, 512, 256)):
    """多分辨率谱收敛 + log 幅度损失（声码器训练用）。"""
    loss = 0.0
    for n in fft_sizes:
        if y.shape[-1] < n:
            continue
        window = torch.hann_window(n, device=y.device, dtype=y.dtype)
        Y = torch.stft(y.squeeze(1), n, hop_length=n // 4, window=window, return_complex=True)
        Yh = torch.stft(y_hat.squeeze(1), n, hop_length=n // 4, window=window, return_complex=True)
        sc = (Y.abs() - Yh.abs()).square().sum() / (Y.abs().square().sum() + 1e-6)
        mag = F.l1_loss(torch.log(Y.abs() + 1e-6), torch.log(Yh.abs() + 1e-6))
        loss = loss + sc + mag
    return loss / len(fft_sizes)


def mel_spectral_loss(y_hat, y, cfg):
    """保留的线性 mel L1（旧路径/兼容）。批3 起 VAE 后端改用 vae_logmel_loss。"""
    with torch.autocast(device_type=y_hat.device.type, enabled=False):
        n = min(y_hat.shape[-1], y.shape[-1])
        transform = _mel_transform_for(y_hat, cfg)
        a = transform(y_hat.float()[..., :n])
        b = transform(y.float()[..., :n])
        return F.l1_loss(a, b)


@lru_cache(maxsize=16)
def _librosa_mel_fb(sr, n_fft, n_mels, f_min, f_max):
    """librosa.filters.mel 矩阵（slaney 归一化），逐位对齐 vendored 特征提取器。"""
    import librosa
    fb = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=f_min, fmax=f_max)
    return torch.as_tensor(fb, dtype=torch.float32)  # [n_mels, n_fft//2+1]


def vae_logmel_loss(y_hat, y, cfg):
    """VAE-SiFiGAN 声码器微调的 mel 重建损失（批3）。

    口径逐位对齐 vendored `log_mel_spectrogram`（实测 mean|Δ|≈0.009dB）：
      hann(1024) STFT(center=reflect, hop=120) -> |幅度| -> librosa mel basis
      -> 20*log10(clip(·,1e-7)) 即 dB。
    归一化域 L1：用 cfg.data 的 VAE logmsp 统计量 (dB-mean)/scale 归一到 O(1)，
    避免静音 -140dB 与有声 -20dB 等权（审查 P1-1/P1-2）。

    hotfix H2：缺统计量**直接报错**，不再提供"固定尺度 /20"兜底——那是同一类静默
    降级，一个函数里留两条路迟早走错。单一真源 config/vae_stats.json 由 build() 注入。
    """
    with torch.autocast(device_type=y_hat.device.type, enabled=False):
        a = cfg.audio
        n = min(y_hat.shape[-1], y.shape[-1])
        sr, n_fft, hop = int(a.sample_rate), int(a.n_fft), int(a.hop_length)
        win = int(a.win_length)
        device = y_hat.device
        window = torch.hann_window(win, device=device, dtype=torch.float32)
        fb = _librosa_mel_fb(sr, n_fft, int(a.n_mels), float(a.mel_fmin),
                            float(a.mel_fmax)).to(device)

        def _db(x):
            x = x.float()[..., :n]
            if x.dim() == 3 and x.shape[1] == 1:
                x = x.squeeze(1)
            # 审查 P1-7：目标 acoustic 是 70Hz 高通后提的 mel，损失必须同域。
            x = highpass_wav(x, sr, device)
            stft = torch.stft(x, n_fft, hop_length=hop, win_length=win, window=window,
                              pad_mode="reflect", center=True, return_complex=True)
            mag = stft.abs().transpose(-2, -1)  # [...,frames,fft//2+1]
            return 20.0 * torch.log10((mag @ fb.T).clamp_min(1e-7))

        db_hat, db = _db(y_hat), _db(y)
        d = getattr(cfg, "data", None)
        vmean = getattr(d, "vae_mean", None) if d is not None else None
        vscale = getattr(d, "vae_scale", None) if d is not None else None
        if not (isinstance(vmean, (list, tuple)) and isinstance(vscale, (list, tuple))
                and len(vmean) == db.shape[-1] and len(vscale) == db.shape[-1]):
            raise RuntimeError(
                "[vae_logmel_loss] 缺 VAE logmsp 统计量（cfg.data.vae_mean/scale）。"
                "单一真源 config/vae_stats.json 应由 build() 注入；禁止静默降级到固定尺度。")
        mean = torch.as_tensor(vmean, device=device, dtype=torch.float32).view(1, 1, -1)
        scale = torch.as_tensor(vscale, device=device, dtype=torch.float32).view(1, 1, -1)
        return F.l1_loss((db_hat - mean) / scale, (db - mean) / scale)


def source_regularization(source, cfg):
    """简化的源正则/ResidualLoss：源激励 mel 对数谱应向频率维均值（平坦谱）靠拢。

    官方 ResidualLoss 用 CheapTrick 从真值扣掉谱包络后做 L1；这里避免额外依赖，
    用同长度的 mel 平坦度 L2 作为源正则，权重由 train.voc_lam_residual 控制。
    """
    with torch.autocast(device_type=source.device.type, enabled=False):
        mel = _mel_transform_for(source, cfg)(source.float())  # [B,1,n_mels,F] 或 [B,n_mels,F]
        if mel.dim() == 4 and mel.shape[1] == 1:
            mel = mel.squeeze(1)   # 去掉 mel 变换的单例通道维 → [B,n_mels,F]
        log_mel = torch.log(mel.clamp_min(1e-5))
        # 审查 P3（第五轮）：旧写法 target 为 [B,1,F]、input 为 [B,n_mels,F]，
        # F.mse_loss 每次都发 broadcast UserWarning 且语义含混。显式 expand_as
        # 数值逐位不变，但目标形状与输入严格一致，消除警告与歧义。
        flat = log_mel.mean(dim=-2, keepdim=True).expand_as(log_mel)
        return F.mse_loss(log_mel, flat)


def wsola_stitch(chunks, overlap: int = 0, search: int = 0, fade: int = 0):
    """时长守恒的分块拼接；保留旧函数名仅为兼容 smoke_test 等调用方。

    旧实现在 overlap 区做互相关搜索最佳位移，并 `pieces[-1][:-f]` 删掉 f 个真实
    样本：既丢时长（16 块 ×3840 可丢 ~600 ms），又把不同时间段的波形按相关性
    错位对齐，直接抹掉瞬态，违反 FINAL_PLAN §9"别用 WSOLA 抹瞬态"。

    现在调用方用"带前缀上下文生成 + 全局相位"让块在生成阶段就天然时间对齐，
    因此这里只做直接拼接：`overlap`/`search` 仅为兼容旧签名而保留，不参与任何
    对齐、也不删除样本。`fade>0` 时只在接缝两侧做幅度斜坡，时长仍严格守恒。
    """
    chunks = [np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks]
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    if len(chunks) == 1:
        return chunks[0]
    out = [c.copy() for c in chunks]
    f = max(0, int(fade))
    if f > 1:
        for i in range(len(out) - 1):
            m = min(f, len(out[i]), len(out[i + 1]))
            if m <= 1:
                continue
            ramp = np.linspace(1.0, 0.0, m, dtype=np.float32)
            out[i][-m:] *= ramp           # 前块尾部渐弱（不删样本）
            out[i + 1][:m] *= ramp[::-1]  # 后块头部渐强（不混不同时间段）
    return np.concatenate(out)


def save_wav(path: str, wav, sample_rate: int):
    if isinstance(wav, torch.Tensor):
        wav = wav.detach().cpu().numpy()
    wav = np.asarray(wav).reshape(-1)
    sf.write(path, wav, sample_rate)
