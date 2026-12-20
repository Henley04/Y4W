"""声码器：官方 SiFi-GAN 生成器结构 + 官方预训练权重微调接口。

实现逐行对齐 vendored 官方源码 `third_party/sifigan_official/sifigan/`：
- `input_conv` -> `sn`(source: emb + downsamples + upsamples + AdaptiveResidualBlock
  + output_conv) 与 `fn`(filter: downsamples + upsamples + ResidualBlock + output_conv)，
  两路并行，在音频采样率上做加法注入；
- 全 conv（含 ConvTranspose1d）带 weight_norm，state_dict 键名为 `weight_g`/`weight_v`；
- `forward(x, c, d)` 中 x=F0 正弦源、c=43 维特征、d=4 个 F0 自适应膨胀因子，
  与官方 checkpoint 的 288 个键天然一一对应（共 11,303,652 参数）。

对外接口保持不变：`forward/infer_block/reinit_first_layer/load_pretrained/
freeze_lora_base/trainable_params/unfreeze_all`，另加 `param_groups` 供 07 做分层 LR、
`forward_with_source` 供 07 取源激励做 residual loss。
`arch=legacy` 时仍返回文件末尾的 `LegacySVSGenerator`。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import ConvNorm, ResBlock1D
from .lora import inject_lora_by_path, lora_key_aliases


# ---------------------------------------------------------------------------
# F0 正弦激励（200 Hz 帧率输入 -> 音频采样率输出，逐采样累加相位）
# ---------------------------------------------------------------------------

class SineSource(nn.Module):
    """F0 -> 正弦激励源（音频采样率）；带相位状态，支持分块连续。

    200 Hz 帧率的 f0/voicing 用零阶保持上采样到采样点，再逐采样累加相位；
    此前按 200 Hz 采样 sin(k·phase) 会把 100/200/400 Hz 等音高折叠混叠。
    """

    def __init__(self, sample_rate: int, harmonic_num: int = 8, noise_std: float = 0.02, hop: int = 120):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.harmonic_num = int(harmonic_num)
        self.noise_std = float(noise_std)
        self.hop = int(hop)
        # 用普通 float 而非 buffer：避免给官方 state_dict 增添 `source.two_pi` 键。
        self.two_pi = 2.0 * math.pi

    def forward(self, f0_hz, voicing=None, phase_state=None, noise=None, harmonic_scale=1.0):
        """f0_hz [B,T200] -> src [B,1,T200*hop], new_phase [B]。

        harmonic_scale 只缩放谐波正弦分量；噪声分量始终是 noise_std * noise，
        不参与幅度对齐（否则清音帧噪声会被 sine_amp/harmonic_sum≈0.037 压成
        1e-4 量级，远低于官方 noise_std=0.003，清音 sn 先验近乎静音）。
        """
        B, T = f0_hz.shape
        dev = f0_hz.device
        Ta = T * self.hop
        phase0 = torch.zeros(B, device=dev, dtype=f0_hz.dtype) if phase_state is None else phase_state
        phase0 = phase0.to(dtype=f0_hz.dtype)
        f0_a = f0_hz.repeat_interleave(self.hop, dim=-1)
        inc = self.two_pi * f0_a / float(self.sample_rate)
        # float64 cumsum：保证整段与分块推理逐样本一致
        acc = torch.cumsum(inc.to(torch.float64), dim=-1) + phase0[:, None].to(torch.float64)
        phase = torch.remainder(acc, self.two_pi).to(dtype=f0_hz.dtype)
        new_phase = phase[:, -1].detach().clone()
        harmonic = torch.zeros(B, Ta, device=dev, dtype=f0_hz.dtype)
        for k in range(1, self.harmonic_num + 1):
            harmonic = harmonic + torch.sin(k * phase) / k
        if noise is None:
            noise = torch.randn(B, Ta, device=dev, dtype=f0_hz.dtype)
        elif noise.shape[-1] == T:
            noise = noise.repeat_interleave(self.hop, dim=-1)
        if noise.shape[-1] != Ta:
            raise ValueError(f"noise 长度须为 Taudio={Ta} 或帧长={T}，实际 {noise.shape[-1]}")
        harmonic = harmonic * float(harmonic_scale)
        noise_component = self.noise_std * noise
        if voicing is not None:
            va = voicing.repeat_interleave(self.hop, dim=-1)
            src = harmonic * va + noise_component * (1.0 - va)
        else:
            src = harmonic + noise_component
        return src.unsqueeze(1), new_phase


# ---------------------------------------------------------------------------
# 官方 SiFi-GAN 组件（与 vendored 源码同名，键名一致）
# ---------------------------------------------------------------------------

def _pd_indexing(x, d, dilation):
    """官方 `sifigan/utils/index.py: pd_indexing`（忽略其未使用的 batch/ch 索引参数）。"""
    B, C, T = x.shape
    dil = torch.clamp((d * dilation).long(), min=1)          # [B,1,T]
    idx = torch.arange(T, device=x.device).reshape(1, 1, T)
    idxP = (idx - dil).abs() % T                              # reflect padding
    idxF = idx + dil
    idxF = torch.where(idxF >= T, -(idxF % T), idxF)          # 负索引 wrap
    batch_index = torch.arange(B, device=x.device).reshape(B, 1, 1)
    ch_index = torch.arange(C, device=x.device).reshape(1, C, 1)
    return x[batch_index, ch_index, idxP], x[batch_index, ch_index, idxF]


class ResidualBlock(nn.Module):
    """官方 filter-net 残差块：纯 激活 + 膨胀卷积 + 逐层残差，无 BatchNorm。"""

    def __init__(self, kernel_size=3, channels=512, dilations=(1, 3, 5), bias=True,
                 use_additional_convs=False):
        super().__init__()
        self.use_additional_convs = use_additional_convs
        self.convs1 = nn.ModuleList()
        if use_additional_convs:
            self.convs2 = nn.ModuleList()
        assert kernel_size % 2 == 1
        for dilation in dilations:
            self.convs1 += [nn.Sequential(
                nn.LeakyReLU(0.1),
                nn.Conv1d(channels, channels, kernel_size, dilation=dilation,
                          bias=bias, padding=(kernel_size - 1) // 2 * dilation),
            )]
            if use_additional_convs:
                self.convs2 += [nn.Sequential(
                    nn.LeakyReLU(0.1),
                    nn.Conv1d(channels, channels, kernel_size, dilation=1,
                              bias=bias, padding=(kernel_size - 1) // 2),
                )]

    def forward(self, x):
        for i in range(len(self.convs1)):
            xt = self.convs1[i](x)
            if self.use_additional_convs:
                xt = self.convs2[i](xt)
            x = xt + x
        return x


class AdaptiveResidualBlock(nn.Module):
    """官方 source-net 音高自适应膨胀残差块（convsC/P/F + 可选 convsA）。"""

    def __init__(self, kernel_size=3, channels=512, dilations=(1, 2), bias=True,
                 use_additional_convs=True):
        super().__init__()
        assert kernel_size == 3, "官方仅支持 kernel_size=3"
        self.channels = int(channels)
        self.dilations = tuple(dilations)
        self.use_additional_convs = bool(use_additional_convs)
        self.nonlinears = nn.ModuleList([nn.LeakyReLU(0.1) for _ in self.dilations])
        self.convsC = nn.ModuleList([nn.Conv1d(channels, channels, 1, bias=bias)
                                     for _ in self.dilations])
        self.convsP = nn.ModuleList([nn.Conv1d(channels, channels, 1, bias=bias)
                                     for _ in self.dilations])
        self.convsF = nn.ModuleList([nn.Conv1d(channels, channels, 1, bias=bias)
                                     for _ in self.dilations])
        if use_additional_convs:
            self.convsA = nn.ModuleList([nn.Sequential(
                nn.LeakyReLU(0.1),
                nn.Conv1d(channels, channels, 3, bias=bias, padding=1),
            ) for _ in self.dilations])

    def forward(self, x, d):
        for i, dilation in enumerate(self.dilations):
            xt = self.nonlinears[i](x)
            xP, xF = _pd_indexing(xt, d, dilation)
            xt = self.convsC[i](xt) + self.convsP[i](xP) + self.convsF[i](xF)
            if self.use_additional_convs:
                xt = self.convsA[i](xt)
            x = xt + x
        return x


class _OfficialSiFiGANCore(nn.Module):
    """官方 `SiFiGANGenerator` 的等价实现（键名/前向逐行对齐）。"""

    def __init__(self, cfg):
        super().__init__()
        v = cfg.vocoder
        channels = int(v.channels)
        kernel_size = int(v.kernel_size)
        up_rates = tuple(int(x) for x in v.upsample_rates)
        up_kernels = tuple(int(x) for x in v.upsample_kernel_sizes)
        assert len(up_rates) == len(up_kernels) == 4
        assert all(k == 2 * r for k, r in zip(up_kernels, up_rates)), \
            "官方要求 upsample_kernel_sizes[i] == 2 * upsample_scales[i]"
        assert channels % (2 ** len(up_rates)) == 0, \
            f"channels={channels} 须能被 {2 ** len(up_rates)} 整除（官方通道逐层减半）"

        src_dilations = [list(x) for x in v.source_dilations]
        filt_kernels = [int(x) for x in v.filter_kernel_sizes]
        filt_dilations = [list(x) for x in v.filter_dilations]
        assert len(src_dilations) == len(up_rates) and len(filt_dilations) == len(up_rates)

        self.num_upsamples = len(up_kernels)
        self.sn = nn.ModuleDict()
        self.fn = nn.ModuleDict()
        self.input_conv = nn.Conv1d(
            int(v.in_channels), channels, kernel_size, bias=True,
            padding=(kernel_size - 1) // 2,
        )

        self.sn["upsamples"] = nn.ModuleList()
        self.fn["upsamples"] = nn.ModuleList()
        self.sn["blocks"] = nn.ModuleList()
        self.fn["blocks"] = nn.ModuleList()
        for i, (rate, k) in enumerate(zip(up_rates, up_kernels)):
            pad = rate // 2 + rate % 2
            op = rate % 2
            for branch in (self.sn, self.fn):
                branch["upsamples"] += [nn.Sequential(
                    nn.LeakyReLU(0.1),
                    nn.ConvTranspose1d(channels // (2 ** i), channels // (2 ** (i + 1)),
                                       k, rate, padding=pad, output_padding=op, bias=True),
                )]
            self.sn["blocks"] += [AdaptiveResidualBlock(
                kernel_size=3, channels=channels // (2 ** (i + 1)),
                dilations=src_dilations[i], bias=True, use_additional_convs=True,
            )]
            for j, fk in enumerate(filt_kernels):
                self.fn["blocks"] += [ResidualBlock(
                    kernel_size=fk, channels=channels // (2 ** (i + 1)),
                    dilations=filt_dilations[i], bias=True, use_additional_convs=False,
                )]

        # 官方用的是上采样 for 循环结束后 i=num_upsamples-1 时的 channels//(2**(i+1))
        last_ch = channels // (2 ** self.num_upsamples)
        self.sn["output_conv"] = nn.Sequential(
            nn.LeakyReLU(), nn.Conv1d(last_ch, 1, kernel_size, padding=(kernel_size - 1) // 2),
        )
        self.fn["output_conv"] = nn.Sequential(
            nn.LeakyReLU(), nn.Conv1d(last_ch, 1, kernel_size, padding=(kernel_size - 1) // 2),
            nn.Tanh(),
        )

        # F0 embedding：1 -> channels/16（官方 512ch 时为 32）
        emb_ch = channels // (2 ** self.num_upsamples)
        self.sn["emb"] = nn.Conv1d(1, emb_ch, kernel_size, bias=True,
                                   padding=(kernel_size - 1) // 2)
        # 源网/滤波网各自的下采样链（official share_downsamples=False）
        for branch in (self.sn, self.fn):
            branch["downsamples"] = nn.ModuleList()
            for i in reversed(range(self.num_upsamples)):
                branch["downsamples"] += [nn.Sequential(
                    nn.Conv1d(channels // (2 ** (i + 1)), channels // (2 ** i),
                              up_kernels[i], up_rates[i],
                              padding=up_rates[i] - (up_kernels[i] % 2 == 0), bias=True),
                    nn.LeakyReLU(0.1),
                )]

        self.apply_weight_norm()

    def apply_weight_norm(self):
        def _apply(m):
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
                nn.utils.weight_norm(m)
        self.apply(_apply)

    def forward(self, x, c, d):
        """x [B,1,Taudio], c [B,43,T200], d: 4×[B,1,Taudio] -> (wav, source_excitation)。"""
        c = self.input_conv(c)
        e = c

        # source network
        x = self.sn["emb"](x)
        embs = [x]
        for i in range(self.num_upsamples - 1):
            x = self.sn["downsamples"][i](x)
            embs += [x]
        for i in range(self.num_upsamples):
            e = self.sn["upsamples"][i](e) + embs[-i - 1]
            e = self.sn["blocks"][i](e, d[i])
        e_ = self.sn["output_conv"](e)

        # filter network
        embs = [e]
        for i in range(self.num_upsamples - 1):
            e = self.fn["downsamples"][i](e)
            embs += [e]
        num_blocks = len(self.fn["blocks"]) // self.num_upsamples
        for i in range(self.num_upsamples):
            c = self.fn["upsamples"][i](c) + embs[-i - 1]
            cs = 0.0
            for j in range(num_blocks):
                cs = cs + self.fn["blocks"][i * num_blocks + j](c)
            c = cs / num_blocks
        c = self.fn["output_conv"](c)
        return c, e_


# ---------------------------------------------------------------------------
# 对外封装：保持项目接口 + 官方权重加载 + LoRA + 分层 LR
# ---------------------------------------------------------------------------

class SiFiGANGenerator(_OfficialSiFiGANCore):
    def __init__(self, cfg):
        super().__init__(cfg)
        v = cfg.vocoder
        a = cfg.audio
        self.cfg = cfg
        self.hop = int(a.hop_length)
        self.sample_rate = int(v.sample_rate)
        self.sine_amp = float(getattr(v, "sine_amp", 0.1))
        # E18：SineSource 是 harmonic_num 个谐波之和（sum(1/k)≈2.7），而官方
        # SignalGenerator 是单正弦幅度 0.1；除以谐波和让总幅度对齐 sine_amp。
        self._harmonic_sum = sum(1.0 / k for k in range(1, int(v.harmonic_num) + 1))
        self.dense_factors = tuple(float(x) for x in getattr(v, "dense_factors", [0.5, 1.0, 4.0, 8.0]))
        self.cumulative_scales = []
        acc = 1
        for r in v.upsample_rates:
            acc *= int(r)
            self.cumulative_scales.append(acc)
        self.cumulative_scales = tuple(self.cumulative_scales)
        assert self.cumulative_scales[-1] == self.hop

        self.source = SineSource(
            self.sample_rate, int(v.harmonic_num), float(v.noise_std), hop=self.hop,
        )
        self.use_lora = bool(getattr(v, "use_lora", False))
        self.lora_injected = 0
        if self.use_lora:
            targets = list(getattr(v, "lora_targets", []))
            # 官方键名是 `fn.blocks.N.convs1.K.1` / `fn.output_conv.1` 这类完整路径，
            # 需要按路径注入（旧的 inject_lora_conv 只看直接子模块名）。
            self.lora_injected = inject_lora_by_path(
                self, targets, int(getattr(v, "lora_rank", 8)),
                float(getattr(v, "lora_alpha", 16.0)), freeze_base=False,
            )
        self._base_frozen = False
        self._loaded_params: set[str] = set()
        # 官方 joblib 统计量（mcep+bap -> in_channels 维），做成 buffer 随
        # state_dict / EMA 传播，保证训练与推理都从同一个入口归一化。
        n_feat = int(v.in_channels)
        self.register_buffer("feat_mean", torch.zeros(1, n_feat, 1))
        self.register_buffer("feat_scale", torch.ones(1, n_feat, 1))
        self._stats_loaded = False
        self._stats_warned = False

    # ---- 官方特征统计量 / 入口归一化 ----
    def _load_feature_stats(self, path, log=print):
        """从权重同目录的 *.joblib 读官方 StandardScaler。

        官方文件是 {'mcep': StandardScaler(40), 'bap': StandardScaler(3), ...}，
        按 mcep+bap 拼成 43 维（[1, C, 1] 匹配 feat [B, C, T]）。失败只告警，
        不阻断训练（退化为单位归一化）。
        """
        try:
            import glob
            import os
            import warnings
            import numpy as np
            import joblib

            cands = sorted(glob.glob(os.path.join(
                os.path.dirname(os.path.abspath(path)), "*.joblib")))
            if not cands:
                return False
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # sklearn 1.1.3 pickle -> 1.8.0 的版本告警
                obj = joblib.load(cands[0])
            if isinstance(obj, dict):
                m, b = obj.get("mcep"), obj.get("bap")
                if m is None or b is None:
                    raise ValueError("joblib 缺少 mcep/bap StandardScaler")
                mean = np.concatenate([np.asarray(m.mean_).reshape(-1),
                                       np.asarray(b.mean_).reshape(-1)])
                scale = np.concatenate([np.asarray(m.scale_).reshape(-1),
                                        np.asarray(b.scale_).reshape(-1)])
            else:
                mean = np.asarray(obj.mean_).reshape(-1)
                scale = np.asarray(obj.scale_).reshape(-1)
            c = int(self.feat_mean.shape[1])
            if mean.size != c or scale.size != c:
                raise ValueError(f"统计量维度 {mean.size} != 声码器输入 {c}")
            if not (np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all()):
                raise ValueError("统计量含非有限值或非正 scale")
            self.feat_mean.copy_(torch.from_numpy(mean.astype(np.float32)).reshape(1, c, 1))
            self.feat_scale.copy_(torch.from_numpy(scale.astype(np.float32)).reshape(1, c, 1))
            self._stats_loaded = True
            log(f"[vocoder] 已加载官方特征统计量 {cands[0]}（{c} 维）")
            return True
        except Exception as exc:
            log(f"[vocoder][warn] 官方特征统计量加载失败，退化为单位归一化: {exc}")
            return False

    def _normalize_feat(self, feat):
        """声码器入口：raw 43 维 -> 官方 joblib 口径（未加载则单位归一化，只告警一次）。"""
        if not self._stats_loaded and not self._stats_warned:
            print("[vocoder][warn] 未加载官方 joblib 特征统计量，使用单位归一化 "
                  "(mean=0, scale=1)；官方先验可能失效")
            self._stats_warned = True
        mean = self.feat_mean.to(dtype=feat.dtype)
        scale = self.feat_scale.to(dtype=feat.dtype)
        return (feat - mean) / scale

    # ---- F0 条件 ----
    def dense_factors_from_f0(self, f0_200):
        """官方 `dilated_factor(cf0, fs, dense_factor)`，重复到各层音频长度。

        官方 dense_factors=[0.5,1,4,8]，逐层重复 cumprod(upsample_scales)=[5,20,60,120]。
        清浊帧（f0<=0）按官方做法用 fs/dense_factor 填充，得到 d=1。
        """
        out = []
        for df, us in zip(self.dense_factors, self.cumulative_scales):
            f = torch.where(f0_200 > 0, f0_200,
                            torch.full_like(f0_200, self.sample_rate / df))
            d = (self.sample_rate / df) / f.clamp_min(1.0e-5)
            out.append(d.repeat_interleave(us, dim=-1).unsqueeze(1))
        return out

    def upsample_filter(self, f):
        """仅走 fn.upsamples（供结构回归测试走与 forward 相同的层）。"""
        for up in self.fn["upsamples"]:
            f = up(f)
        return f

    def forward_with_source(self, feat, f0_200, voicing_200, phase_state=None, noise=None):
        """返回 (wav, source_excitation, new_phase)；07 的 residual loss 用第二个返回值。"""
        T = feat.shape[-1]
        Taudio = T * self.hop
        if f0_200.shape[-1] != T:
            f0_200 = F.interpolate(f0_200.unsqueeze(1), size=T, mode="linear",
                                   align_corners=False).squeeze(1)
            voicing_200 = F.interpolate(voicing_200.unsqueeze(1), size=T, mode="linear",
                                        align_corners=False).squeeze(1)
        # 官方 SignalGenerator 单正弦幅度 0.1（noise 0.003）；本实现含多个谐波，
        # 在 SineSource 内部只对谐波做幅度对齐到 sine_amp，噪声保持 noise_std，
        # 避免把预训练 sn.emb 推出训练分布的同时让清音帧近乎静音。
        src, new_phase = self.source(
            f0_200, voicing_200, phase_state=phase_state, noise=noise,
            harmonic_scale=self.sine_amp / self._harmonic_sum,
        )
        if src.shape[-1] != Taudio:
            src = F.pad(src, (0, Taudio - src.shape[-1])) if src.shape[-1] < Taudio \
                else src[..., :Taudio]
        d = self.dense_factors_from_f0(f0_200)
        # 归一化放进 forward 内部：训练/推理所有调用点共用同一入口，杜绝分布错配。
        wav, excitation = super().forward(src, self._normalize_feat(feat), d)
        return wav, excitation, new_phase

    def forward(self, feat, f0_200, voicing_200, phase_state=None, noise=None):
        wav, _, new_phase = self.forward_with_source(
            feat, f0_200, voicing_200, phase_state=phase_state, noise=noise)
        return wav, new_phase

    def infer_block(self, feat, f0_200, voicing_200, phase_state=None, noise=None):
        """实时分块：phase_state 保持正弦源相位连续；膨胀卷积缓存待后续实现。"""
        return self.forward(feat, f0_200, voicing_200, phase_state=phase_state, noise=noise)

    # ---- 预训练加载 ----
    @staticmethod
    def _reinit_conv(conv):
        if hasattr(conv, "weight_v"):           # weight_norm
            nn.init.kaiming_normal_(conv.weight_v, a=0.01)  # B6: √5 使初始增益偏小 2.45×
            nn.init.constant_(conv.weight_g, 1.0)
        else:
            nn.init.kaiming_normal_(conv.weight, a=0.01)  # B6: √5 使初始增益偏小 2.45×
        if conv.bias is not None:
            nn.init.zeros_(conv.bias)

    def reinit_first_layer(self):
        """第一层重新初始化（官方 input_conv：43 维 WORLD 特征 -> 512 通道）。"""
        self._reinit_conv(self.input_conv)

    def load_pretrained(self, path, log=print):
        """加载官方 checkpoint 的 `ck['model']['generator']`；形状不符显式计入 shape_skipped。"""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            sd = ckpt.get("model", ckpt)
            if isinstance(sd, dict) and "generator" in sd:
                sd = sd["generator"]
            elif isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
        else:
            sd = ckpt
        sd = {k.replace("generator.", ""): v for k, v in sd.items()}

        # 输入域统计量与权重无关：即使 first_layer_reinit 重初始化 input_conv 也要加载。
        self._load_feature_stats(path, log)

        own = self.state_dict()
        alias = lora_key_aliases(own)
        first_reinit = bool(self.cfg.vocoder.get("first_layer_reinit", True))
        loaded, skipped, shape_skipped = [], [], []
        for k, v in sd.items():
            if k in ("feat_mean", "feat_scale"):
                continue  # 模型自带统计量，不接受 checkpoint 覆盖
            target = k if k in own else alias.get(k)
            if target is None:
                skipped.append(k)
                continue
            if first_reinit and "input_conv." in k:
                skipped.append(k)
                continue
            if tuple(own[target].shape) != tuple(v.shape):
                skipped.append(k + "(shape)")
                shape_skipped.append(k)
                continue
            own[target] = v.to(dtype=own[target].dtype, device=own[target].device)
            loaded.append(target)
        self.load_state_dict(own, strict=True)   # 严禁 strict=False 吞形状不匹配
        self._loaded_params = set(loaded)
        report = {
            "loaded": len(loaded), "skipped": len(skipped),
            "shape_skipped": len(shape_skipped),
            "shape_skipped_keys": shape_skipped[:10],
            "skipped_keys": skipped[:10],
            "loaded_keys": loaded,
        }
        log(f"[vocoder] 预训练加载: loaded={report['loaded']} skipped={report['skipped']}"
            f"（其中形状不匹配 {len(shape_skipped)}）")
        if shape_skipped:
            log(f"[vocoder][warn] 形状不匹配被跳过（无法复用官方先验，将从随机初始化开训）："
                f"{shape_skipped[:6]}{' ...' if len(shape_skipped) > 6 else ''}")
        elif skipped:
            log(f"[vocoder] 跳过键前 10 个: {skipped[:10]}")
        if loaded and self.use_lora:
            self.freeze_lora_base()
            report["base_frozen"] = True
            log("[vocoder] 已加载预训练且启用 LoRA：只冻结被 LoRA 包装的 base，其余层按分层 LR 微调")
        return report

    # ---- 冻结 / 可训参数 / 分层 LR ----
    def freeze_lora_base(self):
        """只冻结**已加载官方权重**的 LoRA base。

        部分加载时未加载的 base 是随机初始化层，必须保持可训；此前无条件冻结
        全部 base 会把这些随机层永久锁死（2026-12-19 审计 P1）。
        """
        from .lora import LoRAConv1d
        for name, m in self.named_modules():
            if not isinstance(m, LoRAConv1d):
                continue
            for pn, p in m.base.named_parameters():
                if f"{name}.base.{pn}" in self._loaded_params:
                    p.requires_grad_(False)
                    self._base_frozen = True

    def _sync_requires_grad(self, params):
        keep = {id(p) for p in params}
        for p in self.parameters():
            p.requires_grad_(id(p) in keep)

    def trainable_params(self, first_layer_reinit: bool = True):
        """预训练微调协议：源网 sn.* 低 LR（由 param_groups 分组）、滤波网 fn.* 正常 LR。

        已加载官方先验的 LoRA base 冻结；部分加载时未加载的 base（随机初始化）必须
        可训；被重初始化的 input_conv 必须训；其余层均纳入 optimizer，保证
        requires_grad 与 optimizer 参数严格一致（否则梯度会累积并被 clip 计入范数）。
        """
        if not self._loaded_params:
            self.unfreeze_all()
            return list(self.parameters())
        out = []
        for n, p in self.named_parameters():
            if ".base." in n and n in self._loaded_params:
                continue          # 已被官方权重填充的 LoRA base 保持冻结
            out.append(p)         # LoRA A/B、未加载 base、input_conv 与其它层
        self._sync_requires_grad(out)
        return out

    def param_groups(self, first_layer_reinit: bool = True):
        """返回 {'source': [...], 'filter': [...]}，供 07 建 Adam param group。"""
        params = self.trainable_params(first_layer_reinit)
        names = {id(p): n for n, p in self.named_parameters()}
        source = [p for p in params if names[id(p)].startswith("sn.")]
        filt = [p for p in params if not names[id(p)].startswith("sn.")]
        return {"source": source, "filter": filt}

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad_(True)
        self._base_frozen = False


# ---------------------------------------------------------------------------
# legacy 自研声码器（兼容，不参与 A 路线）
# ---------------------------------------------------------------------------

class HarmonicSource(nn.Module):
    def __init__(self, harmonic_num: int, sample_rate: int, noise_std: float):
        super().__init__()
        self.harmonic_num = harmonic_num
        self.sample_rate = sample_rate
        self.noise_std = noise_std
        self.register_buffer("two_pi", torch.tensor(2.0 * math.pi))

    def forward(self, f0_hz, voicing, phase_state=None, noise=None):
        B, T = f0_hz.shape
        dev = f0_hz.device
        phase0 = torch.zeros(B, device=dev) if phase_state is None else phase_state
        inc = self.two_pi * f0_hz / float(self.sample_rate)
        phase = torch.remainder(torch.cumsum(inc, dim=-1) + phase0[:, None], self.two_pi)
        new_phase = phase[:, -1].detach().clone()
        src = torch.zeros(B, T, device=dev, dtype=f0_hz.dtype)
        for k in range(1, self.harmonic_num + 1):
            src = src + torch.sin(k * phase) / k
        if noise is None:
            noise = torch.randn(B, T, device=dev, dtype=f0_hz.dtype)
        src = src * voicing + noise * self.noise_std * (1.0 - voicing)
        return src.unsqueeze(1), new_phase


class LegacySVSGenerator(nn.Module):
    """旧自研结构（mel 进 mel 出），仅 config vocoder.arch=legacy 时使用。"""

    def __init__(self, cfg):
        super().__init__()
        v, a = cfg.vocoder, cfg.audio
        ch = v.base_channels
        assert math.prod(v.upsample_rates) == a.hop_length
        self.source = HarmonicSource(v.harmonic_num, v.sample_rate, v.noise_std)
        self.pre = ConvNorm(v.n_mels, ch * 16, 7)
        ups, c = [], ch * 16
        for rate, kernel in zip(v.upsample_rates, v.upsample_kernel_sizes):
            ups.append(nn.Sequential(
                nn.Upsample(scale_factor=rate, mode="linear", align_corners=False),
                ConvNorm(c, c // 2, kernel),
            ))
            c //= 2
        self.ups = nn.ModuleList(ups)
        self.src_proj = ConvNorm(1, ch, 5)
        self.resblocks = nn.ModuleList([
            ResBlock1D(ch * 2, k, (1, 1), 0.0)
            for k in getattr(v, "resblock_kernel_sizes", [3, 7, 11])
        ])
        self.fuse = ConvNorm(ch * 2, ch, 5)
        self.out = nn.Conv1d(ch, 1, 7, padding=3)

    def forward(self, mel, f0_200, voicing_200, phase_state=None, noise=None):
        B, _, T = mel.shape
        h = self.pre(mel)
        for up in self.ups:
            h = up(h)
        Taudio = h.shape[-1]
        f0 = F.interpolate(f0_200.unsqueeze(1), size=Taudio, mode="linear", align_corners=False).squeeze(1)
        voicing = F.interpolate(voicing_200.unsqueeze(1), size=Taudio, mode="linear", align_corners=False).squeeze(1)
        src, new_phase = self.source(f0, voicing, phase_state=phase_state, noise=noise)
        h = torch.cat([h, self.src_proj(src)], dim=1)
        for block in self.resblocks:
            h = block(h)
        wav = torch.tanh(self.out(self.fuse(h)))
        return wav, new_phase

    def infer_block(self, mel, f0_200, voicing_200, phase_state=None, noise=None):
        return self.forward(mel, f0_200, voicing_200, phase_state=phase_state, noise=noise)


def build_vocoder(cfg):
    arch = getattr(cfg.vocoder, "arch", "sifigan")
    if arch == "sifigan":
        return SiFiGANGenerator(cfg)
    if arch == "vae_sifigan":
        from .vae_vocoder import VAESiFiGANWrapper
        return VAESiFiGANWrapper(cfg)
    if arch == "legacy":
        return LegacySVSGenerator(cfg)
    raise ValueError(f"未知声码器架构: {arch}")


SVSGenerator = SiFiGANGenerator
