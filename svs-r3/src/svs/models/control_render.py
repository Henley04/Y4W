"""五个确定性 DSP 控制旋钮的渲染（apply）逻辑。

作用点（用户指定，不改）：
- energy / brightness / formant -> **mel 输出**（80 维 log-mel(dB)）；
- vibrato                       -> **F0 输入**；
- breathiness                   -> **声码器激励**（sine + noise 源）。
tension（FiLM，耦合主干）不在本模块。

域约定（关键，勿改）：
- mel_db: [B, C, T] log-mel(dB)，librosa 口径 20*log10(mel)，典型 [-140, -1.8]，
  均值约 -50、尺度约 13.7（单一真源 config/vae_stats.json）。三个 mel 旋钮全部在
  **dB 域做加性/插值操作**：dB 加常数等价线性域乘常数，天然单调且不会破坏
  VAE-SiFiGAN 的 (dB-mean)/scale 归一化先验。能量/亮度刻意不做硬 clip（否则
  高频 bin 堆到 -1.8 会抬高 brightness 代理，串扰 47.7%）；共振峰是域内线性
  插值，且逐帧减去再加回均值以严格保持能量代理。
- f0: [B, T] Hz；vibrato 在 **cents 域**加性调制：f0' = f0 * 2^(cents/1200)，
  只在 voicing > 0.5 的帧生效，清音帧逐位不变。
- excitation/noise: 采样点级 [B, Ta]（Ta = T*hop）；breathiness 把噪声按激励 RMS
  归一化后与激励线性混合。推理接线也可复用 vae_vocoder 现有的 sine_scale/noise_scale
  钩子（见 breathiness_scales）。

控制量约定：**signed [-1, 1]，neutral = 0**。与项目已有 [0,1] 反演曲线
（control_inversion.apply_control_normalizer）的换算为 `signed = 2*u - 1`。
neutral 时所有函数**提前返回原张量/常量 1.0**，保证逐位恒等（G9，max|diff|==0）。
"""
from __future__ import annotations

import math

import torch

NEUTRAL = 0.0
RENDER_CONTROL_NAMES = ("energy", "brightness", "formant", "vibrato", "breathiness")

# log-mel(dB) 合法域（与 synthetic.py / VAE 先验一致）
MEL_DB_MIN = -140.0
MEL_DB_MAX = -1.8

# 满量程（amount = +1）参数；负 amount 反向、同幅度
ENERGY_MAX_DB = 12.0          # ±12 dB 整体增益
BRIGHTNESS_MAX_TILT_DB = 6.0  # bin0=-1 -> bin(C-1)=+1 的线性斜率，±6 dB
FORMANT_MAX_SHIFT_BINS = 6.0  # 谱包络沿 mel 轴平移，+ 表示峰向高频移动
VIBRATO_MAX_CENTS = 60.0      # ±60 音分，rate 默认 5.5 Hz
BREATHINESS_MAX_MIX = 0.8     # 噪声占比最多 80%（剩余为原激励）

# breathiness_scales 的满量程调制强度（走 vae_vocoder 现有钩子时）
BREATH_SINE_CUT = 0.6
BREATH_NOISE_BOOST = 1.5


def _is_neutral(amount) -> bool:
    """amount 是否严格等于 neutral（标量或全零张量）。"""
    if torch.is_tensor(amount):
        return bool(torch.all(amount == NEUTRAL))
    return float(amount) == NEUTRAL


def _broadcast(amount, target: torch.Tensor):
    """把标量 / [B] / [B,T] 的 amount 变成可广播到 target 的形式。

    mel [B,C,T]: [B]->[B,1,1], [B,T]->[B,1,T]；
    f0/excitation [B,Ta]: [B]->[B,1], [B,Ta] 原样。标量原样。
    """
    if not torch.is_tensor(amount):
        return amount
    if amount.dim() == 1 and target.dim() >= 2:
        shape = [1] * target.dim()
        shape[0] = amount.shape[0]
        return amount.view(shape)
    if amount.dim() == 2 and target.dim() == 3 and tuple(amount.shape) == (target.shape[0], target.shape[2]):
        return amount.unsqueeze(1)
    return amount


def apply_energy(mel_db: torch.Tensor, amount) -> torch.Tensor:
    """整体响度：dB 域加常数 gain = ENERGY_MAX_DB * amount。

    amount=+1 -> +12 dB（线性幅度 x4），-1 -> -12 dB。monotonic in amount。

    刻意**不做硬 clip**：输入 mel 已在上游裁到 [-140,-1.8]，若这里再把 +12 dB
    后的高频 bin 堆到 -1.8，会把高频能量占比抬高（实测 energy->brightness 串扰
    47.7%），破坏正交性。+12 dB 只相当于 VAE 归一化域的 ~0.9σ 越界，先验有
    ±8σ headroom；G12 的 [-200,50] 哨兵负责兜底数值爆炸。
    """
    if _is_neutral(amount):
        return mel_db
    gain = ENERGY_MAX_DB * _broadcast(amount, mel_db)
    return mel_db + gain


def apply_brightness(mel_db: torch.Tensor, amount) -> torch.Tensor:
    """高频倾斜：沿 mel bin 的线性 dB 斜率，斜率 = BRIGHTNESS_MAX_TILT_DB*amount。

    专家修正（2026-12-16）：零均值 dB 斜率只保证 dB 算术均值不变，不保证线性
    能量不变。这里在倾斜后按 mel 域线性功率代理补偿整体增益 g，使
    Σ 10^(M'_k/10) == Σ 10^(M_k/10)（mel 域能量代理守恒；不宣称波形 RMS 严格保持）。
    """
    if _is_neutral(amount):
        return mel_db
    slope = BRIGHTNESS_MAX_TILT_DB * _broadcast(amount, mel_db)
    w = torch.linspace(-1.0, 1.0, mel_db.shape[1], device=mel_db.device,
                       dtype=mel_db.dtype).view(1, -1, 1)
    tilted = mel_db + slope * w
    # 线性能量代理：P = Σ 10^(dB/10)（与通道权重一致）
    p0 = torch.pow(10.0, mel_db / 10.0).sum(dim=1, keepdim=True).clamp_min(1e-30)
    p1 = torch.pow(10.0, tilted / 10.0).sum(dim=1, keepdim=True).clamp_min(1e-30)
    g = 10.0 * torch.log10(p0 / p1)
    return tilted + g


def _formant_shift_bins(amount, B: int, T: int, device, dtype) -> torch.Tensor:
    """把 amount 转成 [B,T] 的 bin 位移（逐帧曲线支持）。"""
    scale = FORMANT_MAX_SHIFT_BINS
    if torch.is_tensor(amount):
        a = amount.to(device=device, dtype=dtype)
        if a.dim() == 0:
            return a.expand(B, T) * scale
        if a.dim() == 1:
            return a[:, None].expand(B, T) * scale
        if a.dim() == 2 and tuple(a.shape) in ((B, T), (B, 1)):
            return a.expand(B, T) * scale
        raise ValueError(f"formant amount 须为标量/[B]/[B,T]/[B,1]，实际 {tuple(a.shape)}")
    return torch.full((B, T), float(amount) * scale, device=device, dtype=dtype)


def apply_formant(mel_db: torch.Tensor, amount) -> torch.Tensor:
    """共振峰/音色：只平移平滑声道谱包络，不整体搬移谐波/噪声细节。

    专家修正（2026-12-16）：直接平移所有 mel bin 会同时移动谐波结构与噪声谱形。
    这里分解 M = E + R：E 为沿 mel 轴的平滑包络（5-bin 均值，边缘 replicate），
    R 为细节残差；仅对 E 做线性插值平移，再加回 R，并逐帧恢复原 dB 均值
    （保证能量零串扰）。正 amount 使峰向高频移动。
    """
    if _is_neutral(amount):
        return mel_db
    B, C, T = mel_db.shape
    shift = _formant_shift_bins(amount, B, T, mel_db.device, mel_db.dtype)  # [B,T]
    frame_mean = mel_db.mean(dim=1, keepdim=True)
    # 平滑包络 E 与细节残差 R
    k = 5 if C >= 5 else (C if C % 2 == 1 else C - 1)
    k = max(1, k)
    pad = k // 2
    # 沿 mel bin 轴（dim=1）平滑：转置到 [B,T,C] 后用 avg_pool1d。
    # 审查 P2：C=2/4 时旧 k=5 或偶 k+pad 会改变输出长度；k 取奇数 ≤ C 保证恒等长度。
    if k > 1 and pad > 0:
        padded = torch.nn.functional.pad(mel_db.transpose(1, 2), (pad, pad), mode="replicate")
        env = torch.nn.functional.avg_pool1d(padded, kernel_size=k, stride=1).transpose(1, 2)
    else:
        env = mel_db
    res = mel_db - env

    # 只平移包络 E（线性插值，边缘 replicate）
    arange = torch.arange(C, device=mel_db.device, dtype=mel_db.dtype).view(1, 1, C)
    src = arange.expand(B, T, C) - shift[..., None]
    lo = src.floor().long().clamp(0, C - 1)
    hi = src.ceil().long().clamp(0, C - 1)
    w = (src - lo.to(src.dtype)).clamp(0.0, 1.0)
    lo, hi, w = lo.permute(0, 2, 1), hi.permute(0, 2, 1), w.permute(0, 2, 1)
    env_shift = env.gather(1, lo) * (1.0 - w) + env.gather(1, hi) * w
    out = env_shift + res
    # 保持每帧 dB 均值（能量代理）逐位不变
    out = out + (frame_mean - out.mean(dim=1, keepdim=True))
    return out


def apply_vibrato(f0: torch.Tensor, voicing: torch.Tensor | None, amount=None,
                  frame_rate: float = 200.0, rate_hz: float = 5.5,
                  *, depth_cents=None, phase_rad: float = 0.0,
                  delay_ms: float = 0.0, attack_ms: float = 0.0,
                  release_ms: float = 0.0) -> torch.Tensor:
    """F0 域周期调制。

    两种调用：
    - 旧接口 amount∈[-1,1]：cents = 60*amount*sin(2π*5.5t)（保持兼容；负值等价
      相位反转，这是被专家指出的旧语义局限）。
    - 新接口 depth_cents>=0（专家建议 2026-12-16）：depth=0 严格恒等；深度线性，
      支持 rate_hz / phase_rad / delay_ms / attack_ms / release_ms；只调制有声帧。
    """
    if depth_cents is None:
        if _is_neutral(amount):
            return f0
        amplitude = VIBRATO_MAX_CENTS * _broadcast(amount, f0)
        T = f0.shape[-1]
        t = torch.arange(T, device=f0.device, dtype=f0.dtype) / float(frame_rate)
        cents = amplitude * torch.sin(2.0 * math.pi * float(rate_hz) * t)[None, :]
        if voicing is not None:
            cents = cents * (voicing > 0.5).to(f0.dtype)
        return f0 * torch.pow(2.0, cents / 1200.0)
    if float(depth_cents) == 0.0:
        return f0
    T = f0.shape[-1]
    t = torch.arange(T, device=f0.device, dtype=f0.dtype) / float(frame_rate)
    # 起音 delay/attack 与收音 release 包络（单位 ms -> s）
    t_sec = t - float(delay_ms) / 1000.0
    env = torch.clamp(t_sec / max(float(attack_ms) / 1000.0, 1e-6), 0.0, 1.0) \
        if attack_ms > 0 else (t_sec >= 0).to(f0.dtype)
    if release_ms > 0:
        rem = (T / float(frame_rate) - t)
        env = env * torch.clamp(rem / (float(release_ms) / 1000.0), 0.0, 1.0)
    cents = float(depth_cents) * env * torch.sin(
        2.0 * math.pi * float(rate_hz) * t + float(phase_rad))
    if voicing is not None:
        cents = cents * (voicing > 0.5).to(f0.dtype)
    return f0 * torch.pow(2.0, cents / 1200.0)


def apply_breathiness(noise: torch.Tensor, excitation: torch.Tensor, amount) -> torch.Tensor:
    """激励域气声：等功率混合（专家修正 2026-12-16）。

    旧线性混合 out=(1-a)exc+a*n 在 a=0.5 时 RMS 下降 3 dB（能量串扰）。
    改为等功率：theta = (π/2) * clip(amount,0,1) * MAX_MIX，
    out = cos(theta)*exc + sin(theta)*noise_norm（noise 按激励 RMS 缩放）。
    amount<=0 视为 0（真正减少基础激励气声需由模型本身承担，见文档）。
    """
    if _is_neutral(amount):
        return excitation
    if noise.shape != excitation.shape:
        raise ValueError(f"noise/excitation 形状须一致，实际 {tuple(noise.shape)} / {tuple(excitation.shape)}")
    a = amount if torch.is_tensor(amount) else torch.as_tensor(float(amount), dtype=excitation.dtype)
    a = a.to(device=excitation.device, dtype=excitation.dtype).clamp(0.0, 1.0) * BREATHINESS_MAX_MIX
    # 审查 P1：amount 支持标量/[B]/[B,T]（apply_controls(controls=[B,5]) 传 [B]）；
    # [B] 广播到 [B,1]，[B,T] 帧级曲线线性插值到采样点长度 Ta。
    if torch.is_tensor(a):
        B = excitation.shape[0]
        Ta = excitation.shape[-1]
        if a.dim() == 0:
            a = a.reshape(1, 1)
        elif a.dim() == 1 and a.shape[0] == B:
            a = a.view(B, 1)
        elif a.dim() == 2 and a.shape[0] == B and a.shape[-1] != Ta:
            a = torch.nn.functional.interpolate(
                a.unsqueeze(1), size=Ta, mode="linear", align_corners=False).squeeze(1)
        if a.dim() >= 1 and a.shape[0] == 1 and excitation.shape[0] > 1:
            a = a.expand(excitation.shape[0], *a.shape[1:])
    if bool(torch.all(a == 0)):
        return excitation
    theta = (0.5 * math.pi) * a
    exc_rms = excitation.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    noise_rms = noise.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    noise_norm = noise * (exc_rms / noise_rms)
    return torch.cos(theta) * excitation + torch.sin(theta) * noise_norm


def breathiness_scales(amount):
    """气声走 vae_vocoder 现有 sine_scale/noise_scale 钩子时的调制系数。

    VAESiFiGANWrapper._sine_excitation 的 sine_scale/noise_scale 默认 1.0 时
    逐位等价上游；本函数 neutral 严格返回 (1.0, 1.0)，不影响既有行为。
    """
    if _is_neutral(amount):
        return 1.0, 1.0
    a = amount if torch.is_tensor(amount) else torch.as_tensor(float(amount), dtype=torch.float32)
    a = a.to(torch.float32)
    sine = (1.0 - BREATH_SINE_CUT * a).clamp_min(0.1)
    noise = (1.0 + BREATH_NOISE_BOOST * a).clamp_min(0.1)
    return sine, noise


def apply_controls(
    mel_db: torch.Tensor | None = None,
    f0: torch.Tensor | None = None,
    voicing: torch.Tensor | None = None,
    excitation: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
    *,
    energy=0.0, brightness=0.0, formant=0.0, vibrato=0.0, breathiness=0.0,
    vibrato_depth=None, vibrato_phase=0.0, vibrato_delay_ms=0.0,
    vibrato_attack_ms=0.0, vibrato_release_ms=0.0, gain_db=0.0,
    frame_rate: float = 200.0, vibrato_rate_hz: float = 5.5,
    controls=None,
) -> dict:
    """统一推理入口：一次性施加五个旋钮，返回各作用点的结果。

    controls 可选，两种形式（优先级高于同名关键字参数）：
      - dict: {'energy': a, 'brightness': a, ...}，缺省键用关键字参数；
      - Tensor [B,5]（逐样本）或 [B,5,T]（逐帧），通道顺序 RENDER_CONTROL_NAMES。
    返回 dict 含：'mel_db' / 'f0' / 'excitation'（仅传入时）以及
    'sine_scale' / 'noise_scale'（breathiness 走声码器钩子时的系数）。
    未提供张量的键不出现在结果中；全部 neutral 时各输出与输入是同一对象。
    """
    amounts = dict(energy=energy, brightness=brightness, formant=formant,
                   vibrato=vibrato, breathiness=breathiness)
    if controls is not None:
        if isinstance(controls, dict):
            for name in RENDER_CONTROL_NAMES:
                if name in controls:
                    amounts[name] = controls[name]
        elif torch.is_tensor(controls):
            n = len(RENDER_CONTROL_NAMES)
            if controls.dim() == 2:
                if controls.shape[-1] != n:
                    raise ValueError(f"controls [B,5] 末维须为 5，实际 {tuple(controls.shape)}")
                for i, name in enumerate(RENDER_CONTROL_NAMES):
                    amounts[name] = controls[:, i]
            elif controls.dim() == 3:
                if controls.shape[1] != n:
                    raise ValueError(f"controls [B,5,T] 第 1 维须为 5，实际 {tuple(controls.shape)}")
                for i, name in enumerate(RENDER_CONTROL_NAMES):
                    amounts[name] = controls[:, i, :]
            else:
                raise ValueError(f"controls 须为 [B,5] 或 [B,5,T]，实际 {tuple(controls.shape)}")
        else:
            raise TypeError("controls 须为 dict 或 torch.Tensor")
    energy, brightness, formant, vibrato, breathiness = (
        amounts[name] for name in RENDER_CONTROL_NAMES
    )

    out = {}
    if mel_db is not None:
        y = apply_energy(mel_db, energy)
        y = apply_brightness(y, brightness)
        y = apply_formant(y, formant)
        out["mel_db"] = y
    if f0 is not None:
        if vibrato_depth is not None:
            out["f0"] = apply_vibrato(
                f0, voicing, None, frame_rate, vibrato_rate_hz,
                depth_cents=vibrato_depth, phase_rad=vibrato_phase,
                delay_ms=vibrato_delay_ms, attack_ms=vibrato_attack_ms,
                release_ms=vibrato_release_ms)
        else:
            out["f0"] = apply_vibrato(f0, voicing, vibrato, frame_rate, vibrato_rate_hz)
    if excitation is not None:
        if noise is None:
            raise ValueError("excitation 给定时必须同时给 noise（breathiness 需要噪声源）")
        out["excitation"] = apply_breathiness(noise, excitation, breathiness)
    sine_scale, noise_scale = breathiness_scales(breathiness)
    out["sine_scale"] = sine_scale
    out["noise_scale"] = noise_scale
    out["gain_db"] = gain_db
    return out
