"""48 kHz 高频补全旁路（FINAL_PLAN 6.2，24 kHz 主干不变）。

流程：sinc 上采样 -> 两路 STFT -> Linkwitz-Riley 互补掩码频域交叉淡化 -> iSTFT。
有源模式借源音频高频，无源模式用极轻生成器预测高通残差；两种模式共用同一
频域拼接，绝不在时域直接相加。
"""
from __future__ import annotations

import os
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchaudio.functional import resample as _ta_resample
    _HAS_TA = True
except Exception:                                    # pragma: no cover - 环境相关
    _ta_resample = None
    _HAS_TA = False

HF_SR = 48000


# ---------- 配置小工具：兼容 AttrDict / 普通 dict / 无配置 ----------
def _hf_cfg(cfg):
    if cfg is None:
        return {}
    node = getattr(cfg, "highfreq", None)
    if node is None and isinstance(cfg, dict):
        node = cfg.get("highfreq")
    return node if node is not None else {}


def _val(node, key, default):
    if node is None:
        return default
    if isinstance(node, dict):
        return node.get(key, default)
    return getattr(node, key, default)


def _as_bct(x: torch.Tensor) -> torch.Tensor:
    """[T] / [B,T] / [B,1,T] -> [B,1,T]。"""
    if x.ndim == 1:
        return x[None, None]
    if x.ndim == 2:
        return x[:, None, :]
    if x.ndim == 3:
        return x
    raise ValueError(f"波形维度应为 1/2/3，实际 {x.ndim}")


def _src_sr(cfg) -> int:
    a = getattr(cfg, "audio", None) if cfg is not None else None
    return int(_val(a, "sample_rate", 24000)) if a is not None else 24000


# ---------- 重采样 ----------
def _resample_any(x, orig_freq: int, new_freq: int) -> torch.Tensor:
    """torchaudio sinc 重采样；缺失/失败时退化为线性插值并显式告警。"""
    x = _as_bct(x)
    if orig_freq == new_freq:
        return x
    if _HAS_TA and _ta_resample is not None:
        try:
            return _ta_resample(x, orig_freq, new_freq,
                                resampling_method="sinc_interp_hann")
        except Exception as exc:                     # pragma: no cover - 环境相关
            warnings.warn(f"[highfreq] torchaudio resample 失败({exc})，改用线性插值回退")
    else:
        warnings.warn("[highfreq] 无 torchaudio，改用线性插值回退（12 kHz 以上镜像未被滤除）")
    n = int(round(x.shape[-1] * (new_freq / float(orig_freq))))
    return F.interpolate(x, size=max(1, n), mode="linear", align_corners=False)


def sinc_upsample(wav_24k: torch.Tensor, factor: int = 2,
                  orig_freq: int = 24000) -> torch.Tensor:
    """24 kHz -> 48 kHz（默认 2×）windowed-sinc 插值，输出 [B,1,T*factor]。

    不引入 12 kHz 以上的新信息，仅做采样率对齐。torchaudio 的
    sinc_interp_hann 是 Hann 窗化 sinc 核；不可用时回退线性插值（告警）。
    """
    x = _as_bct(wav_24k)
    target = max(1, int(round(x.shape[-1] * factor)))
    y = _resample_any(x, orig_freq, orig_freq * factor)
    if y.shape[-1] < target:
        y = F.pad(y, (0, target - y.shape[-1]))
    elif y.shape[-1] > target:
        y = y[..., :target]
    return y


# ---------- Linkwitz-Riley 互补掩码 ----------
def linkwitz_riley_masks(freqs, cutoff_hz: float, order: int = 4,
                         sr: int = HF_SR):
    """返回 (M_low, M_high)，逐频点严格互补（M_low = 1 - M_high）。

    约定：`order` 是底层 Butterworth 阶数，LR 由两级级联（平方）得到：
        r = f / fc
        M_high = r^(2*order) / (1 + r^(2*order)),  M_low = 1 - M_high
    用 sigmoid(2*order*log(r)) 等价实现，避免高频端大数幂溢出。
    fc 处 M_high = M_low = 0.5，交叉区平滑、求和恒为 1（flat summation）。
    `sr` 仅作接口对齐：freqs 已经是 Hz 域，不再参与计算。
    """
    f = freqs if torch.is_tensor(freqs) else torch.as_tensor(freqs)
    f = f.to(dtype=torch.float32) if not f.is_floating_point() else f
    fc = float(cutoff_hz)
    if fc <= 0:
        raise ValueError(f"cutoff_hz 必须为正，实际 {fc}")
    r = (f / fc).clamp_min(1e-8)
    m_high = torch.sigmoid((2 * int(order)) * torch.log(r))
    return 1.0 - m_high, m_high


# ---------- 频域交叉淡化（禁止时域直加）----------
def frequency_crossfade(x_up48: torch.Tensor, x_src48: torch.Tensor,
                        cfg) -> torch.Tensor:
    """两路 48k 波形在 STFT 域用 LR 互补掩码拼接，iSTFT 还原，输出 [B,1,T]。

    增益：默认 `gain`（1.0）；`adaptive_gain: true` 时按交叉区（M_low*M_high
    加权）能量比求全局标量增益，再乘 gain，避免拼接处音量突变。
    """
    hf = _hf_cfg(cfg)
    sr = HF_SR
    n_fft = max(16, int(_val(hf, "n_fft", 1024)))
    hop = int(_val(hf, "hop_length", n_fft // 4))
    hop = min(max(1, hop), n_fft // 2)               # 保证 Hann 窗满足 NOLA
    cutoff = float(_val(hf, "cutoff_hz", 12000.0))
    order = int(_val(hf, "order", 4))
    gain = float(_val(hf, "gain", 1.0))
    adaptive = bool(_val(hf, "adaptive_gain", False))

    x_up, x_src = _as_bct(x_up48), _as_bct(x_src48)
    T = min(x_up.shape[-1], x_src.shape[-1])         # 严格等长
    x_up, x_src = x_up[..., :T], x_src[..., :T]
    # 短信号也要能跑：两侧补零后再 STFT，istft 后裁回原始长度
    pad = n_fft if T < n_fft else n_fft // 2
    up_pad = F.pad(x_up[:, 0], (pad, pad))
    src_pad = F.pad(x_src[:, 0], (pad, pad))
    window = torch.hann_window(n_fft, device=x_up.device, dtype=x_up.dtype)
    X = torch.stft(up_pad, n_fft, hop_length=hop, window=window, return_complex=True)
    S = torch.stft(src_pad, n_fft, hop_length=hop, window=window, return_complex=True)

    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sr, device=x_up.device, dtype=x_up.dtype)
    m_low, m_high = linkwitz_riley_masks(freqs, cutoff, order, sr)
    m_low, m_high = m_low.view(1, -1, 1), m_high.view(1, -1, 1)

    if adaptive:
        w = m_low * m_high                            # 交叉区权重，fc 处最大
        e_up = (X.abs().square() * w).sum(dim=(1, 2))
        e_src = (S.abs().square() * w).sum(dim=(1, 2))
        g = (e_up / e_src.clamp_min(1e-8)).sqrt().clamp(0.25, 4.0).view(-1, 1, 1)
        g = g.to(dtype=X.real.dtype)
        # gain 是用户显式音量：增益为 0 必须能静音高频路，不能被自适应值顶替
        gain = gain * g

    X_mix = X * m_low + (S * gain) * m_high   # complex * real，掩码保持实数
    y = torch.istft(X_mix, n_fft, hop_length=hop, window=window,
                    length=up_pad.shape[-1])
    return y[:, pad:pad + T][:, None, :]


# ---------- 无源模式极轻生成器 ----------
class LightHighFreqGenerator(nn.Module):
    """时域对齐的高通残差生成器（约 3.2 万参数，远小于主声码器 VAE-SiFiGAN 20.68M）。

    4 层膨胀 1D 卷积 + 7-tap 输入/输出卷积：感受野覆盖高频局部波形，
    输出与输入逐样本对齐；输出层零初始化，训练起点为「不补高频」。
    """

    def __init__(self, channels: int = 16, n_blocks: int = 4, kernel_size: int = 31):
        super().__init__()
        # 旁路初始化不消耗全局 RNG：避免构造 SVSSystem 时扰动主干各模块的随机序列
        rng_state = torch.get_rng_state()
        try:
            self.in_conv = nn.Conv1d(1, channels, 7, padding=3)
            layers = []
            for i in range(n_blocks):
                dilation = 2 ** i
                layers += [
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Conv1d(channels, channels, kernel_size,
                              padding=(kernel_size // 2) * dilation, dilation=dilation),
                ]
            self.blocks = nn.Sequential(*layers)
            self.out_conv = nn.Conv1d(channels, 1, 7, padding=3)
        finally:
            torch.set_rng_state(rng_state)
        nn.init.zeros_(self.out_conv.weight)     # 起点为「不补高频」
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x_up48: torch.Tensor) -> torch.Tensor:
        x = _as_bct(x_up48)
        return self.out_conv(self.blocks(self.in_conv(x)))


def highfreq_generator_loss(h_pred: torch.Tensor, x_src48: torch.Tensor, cfg):
    """训练损失：高通带 STFT 幅度 L1 + 对齐 L1 + 低频带能量惩罚。

    对齐损失以目标的高通部分（STFT 掩码 + iSTFT）为监督，保证 h_pred 与
    x_up48 逐样本对齐；低频惩罚抑制 12 kHz 以下的相位冲突。
    """
    hf = _hf_cfg(cfg)
    n_fft = max(16, int(_val(hf, "n_fft", 1024)))
    hop = min(max(1, int(_val(hf, "hop_length", n_fft // 4))), n_fft // 2)
    cutoff = float(_val(hf, "cutoff_hz", 12000.0))
    order = int(_val(hf, "order", 4))
    h, src = _as_bct(h_pred), _as_bct(x_src48)
    T = min(h.shape[-1], src.shape[-1])
    h, src = h[..., :T], src[..., :T]
    pad = n_fft if T < n_fft else n_fft // 2
    hp = F.pad(h[:, 0], (pad, pad))
    sp = F.pad(src[:, 0], (pad, pad))
    window = torch.hann_window(n_fft, device=h.device, dtype=h.dtype)
    H = torch.stft(hp, n_fft, hop_length=hop, window=window, return_complex=True)
    S = torch.stft(sp, n_fft, hop_length=hop, window=window, return_complex=True)
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / HF_SR, device=h.device, dtype=h.dtype)
    m_low, m_high = linkwitz_riley_masks(freqs, cutoff, order, HF_SR)
    m_low, m_high = m_low.view(1, -1, 1), m_high.view(1, -1, 1)  # 实数掩码

    mag = F.l1_loss(H.abs() * m_high, S.abs() * m_high)
    low_pen = (H.abs() * m_low).mean()
    tgt_hi = torch.istft(S * m_high, n_fft, hop_length=hop, window=window,
                         length=sp.shape[-1])[:, pad:pad + T]
    align = F.l1_loss(h[:, 0], tgt_hi)

    lam_mag = float(_val(hf, "lam_mag", 1.0))
    lam_align = float(_val(hf, "lam_align", 1.0))
    lam_low = float(_val(hf, "lam_low", 1.0))
    loss = lam_mag * mag + lam_align * align + lam_low * low_pen
    return loss, {"hf_mag": float(mag.detach()), "hf_align": float(align.detach()),
                  "hf_low": float(low_pen.detach())}


# ---------- 统一封装 ----------
class HighFreqEnhancer(nn.Module):
    """24 kHz 波形 -> 48 kHz 波形；有 src 用源高频，无 src 用轻量生成器。"""

    def __init__(self, cfg):
        super().__init__()
        self._cfg = cfg
        hf = _hf_cfg(cfg)
        self.enabled = bool(_val(hf, "enabled", False))
        self.mode = str(_val(hf, "mode", "auto")).lower()
        self.cutoff_hz = float(_val(hf, "cutoff_hz", 12000.0))
        self.order = int(_val(hf, "order", 4))
        self.gain = float(_val(hf, "gain", 1.0))
        self.src_sample_rate = int(_val(hf, "src_sample_rate", HF_SR))
        self.n_fft = int(_val(hf, "n_fft", 1024))
        self.hop_length = int(_val(hf, "hop_length", 256))
        self.adaptive_gain = bool(_val(hf, "adaptive_gain", False))
        self.generator = LightHighFreqGenerator()
        self.hf_trained = False
        ckpt = str(_val(hf, "generator_ckpt", "") or "")
        if ckpt:
            if not os.path.isfile(ckpt):
                warnings.warn(f"[highfreq] generator_ckpt 指定但文件不存在: {ckpt}，按未训练处理")
            else:
                payload = torch.load(ckpt, map_location="cpu", weights_only=False)
                sd = payload.get("generator", payload.get("model", payload))
                try:
                    self.generator.load_state_dict(sd, strict=True)
                except (RuntimeError, TypeError, KeyError, ValueError) as exc:
                    raise RuntimeError(
                        f"[highfreq] 生成器权重加载失败（strict=True，绝不静默吞）: {ckpt}: {exc}"
                    ) from exc
                self.hf_trained = True
                print(f"[highfreq] 已加载训练过的生成器权重: {ckpt} (step={payload.get('step', '?')})")

    def resolve_mode(self, src_48k=None) -> str:
        """供报告使用：实际生效的模式。"""
        if not self.enabled:
            return "disabled"
        if self.mode == "auto":
            return "source" if src_48k is not None else "generator"
        if self.mode == "source" and src_48k is None:
            return "generator_fallback"
        return self.mode

    def forward(self, wav_24k: torch.Tensor,
                src_48k: torch.Tensor | None = None,
                src_sample_rate: int | None = None) -> torch.Tensor:
        """24k -> 48k；`src_sample_rate` 为本次源音频的真实采样率（P0-1）。

        不传时实时读配置（不依赖 __init__ 时的缓存值），保证 08 从文件头读到
        的 sr_file 或运行期配置修改立即生效；最后才回退到构造时的缓存值。

        enabled=False 时完全旁路：原样返回 24 kHz 输入，绝不升采样/进 STFT。
        """
        if not self.enabled:
            return wav_24k

        # sinc 上采样倍数由采样率之比确定；STFT 掩码按 HF_SR 计算，必须保持一致
        src_sr = _src_sr(self._cfg)
        factor = HF_SR // src_sr if src_sr > 0 else 0
        if src_sr <= 0 or src_sr * factor != HF_SR:
            raise ValueError(
                f"[highfreq] audio.sample_rate={src_sr} 无法整除 HF_SR={HF_SR}，"
                "高频旁路的 sinc 倍数与 STFT 采样率必须一致"
            )
        x_up = sinc_upsample(wav_24k, factor=factor, orig_freq=src_sr)
        mode = self.resolve_mode(src_48k)
        if mode not in ("source", "generator", "generator_fallback"):
            warnings.warn(f"[highfreq] 未知 mode={self.mode!r}，按 auto 处理")
            mode = "source" if src_48k is not None else "generator"
        if mode == "generator_fallback":
            warnings.warn("[highfreq] 强制 source 模式但未提供 src_48k，回退生成器")
            mode = "generator"

        if mode == "source":
            live_sr = src_sample_rate if src_sample_rate is not None \
                else _val(_hf_cfg(self._cfg), "src_sample_rate", None)
            sr = int(live_sr or self.src_sample_rate or HF_SR)
            if sr <= 0:
                warnings.warn(f"[highfreq] src_sample_rate={sr} 非法，按 {HF_SR} 处理")
                sr = HF_SR
            x_hi = _resample_any(src_48k, sr, HF_SR)
        else:
            x_hi = self.generator(x_up)

        T = x_up.shape[-1]
        if x_hi.shape[-1] != T:
            delta = x_hi.shape[-1] - T
            frac = abs(delta) / max(1, T)
            act = "截断" if delta > 0 else "补零"
            print(f"[highfreq][warn] 源高频与上采样波形长度不等："
                  f"src={x_hi.shape[-1]} up={T}，按样本{act} {abs(delta)} 个样本")
            if frac > 0.05:
                print(f"[highfreq][warn] 长度差异 {frac:.1%} > 5%，源与上采样波形可能时间轴错位"
                      "（检查源采样率 / 起止时间是否对齐）")
        if x_hi.shape[-1] > T:
            x_hi = x_hi[..., :T]
        elif x_hi.shape[-1] < T:
            x_hi = F.pad(x_hi, (0, T - x_hi.shape[-1]))
        return frequency_crossfade(x_up, x_hi, self._cfg)
