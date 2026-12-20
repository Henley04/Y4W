"""UnivNet 判别器（A 路线声码器对抗训练）：多周期(MPD) + 多分辨率(MRD) 判别器。

每个子判别器返回 (score, feature_maps)；feature_maps 供 feature matching 损失使用。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv2d(in_ch, out_ch, kernel, stride=1, dilation=1):
    k = (kernel[0], kernel[1]) if isinstance(kernel, (tuple, list)) else (kernel, kernel)
    ph = ((k[0] - 1) * dilation) // 2
    pw = ((k[1] - 1) * dilation) // 2
    return nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=(ph, pw), dilation=dilation)


class PeriodDiscriminator(nn.Module):
    """把 1D 波形 reshape 成 [B, period, N] 的 2D 图做判别。"""

    def __init__(self, period, channels=32):
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList([
            _conv2d(1, channels, (5, 3), stride=(1, 1)),
            _conv2d(channels, channels, (5, 3), stride=(2, 1)),
            _conv2d(channels, channels, (5, 3), stride=(4, 1)),
            _conv2d(channels, channels, (5, 3), stride=(8, 1)),
            _conv2d(channels, channels, (5, 3), stride=(16, 1)),
        ])
        self.norm = nn.ModuleList([
            nn.InstanceNorm2d(channels) for _ in range(len(self.convs))
        ])
        self.out = nn.Conv2d(channels, 1, (3, 3), padding=(1, 1))

    def forward(self, x):
        # x [B,1,T]
        B, _, T = x.shape
        p = self.period
        if T % p != 0:
            x = F.pad(x, (0, p - T % p))
        x = x.reshape(B, 1, -1, p).transpose(2, 3)   # [B,1,p,N]
        fmaps = []
        h = x
        for conv, norm in zip(self.convs, self.norm):
            h = F.leaky_relu(norm(conv(h)), 0.2)
            fmaps.append(h)
        score = self.out(h)
        return score, fmaps


class ResolutionDiscriminator(nn.Module):
    """对 STFT 幅度谱做 2D 判别（多分辨率）。"""

    def __init__(self, fft_size, hop_size, win_length, channels=32):
        super().__init__()
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length))
        layers = []
        for i in range(5):
            layers.append(_conv2d(1 if i == 0 else channels, channels, (3, 9), stride=(1, 1 if i == 0 else 2)))
        self.convs = nn.ModuleList(layers)
        self.out = nn.Conv2d(channels, 1, (3, 3), padding=(1, 1))

    def forward(self, x):
        # x [B,1,T]
        y = x.squeeze(1)
        if y.shape[-1] < self.win_length:
            y = F.pad(y, (0, self.win_length - y.shape[-1]))
        spec = torch.stft(
            y, self.fft_size, hop_length=self.hop_size,
            win_length=self.win_length, window=self.window.to(y.device),
            center=True, return_complex=True,
        ).abs().unsqueeze(1)   # [B,1,F,Frames]
        fmaps = []
        h = spec
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.2)
            fmaps.append(h)
        score = self.out(h)
        return score, fmaps


class UnivNetDiscriminator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.discriminator
        self.period_discs = nn.ModuleList([
            PeriodDiscriminator(p, d.channels) for p in d.periods
        ])
        self.res_discs = nn.ModuleList([
            ResolutionDiscriminator(f, h, w, d.channels)
            for f, h, w in zip(d.fft_sizes, d.hop_sizes, d.win_lengths)
        ])

    def forward(self, wav):
        scores, fmaps = [], []
        for disc in self.period_discs:
            s, fm = disc(wav)
            scores.append(s)
            fmaps.append(fm)
        for disc in self.res_discs:
            s, fm = disc(wav)
            scores.append(s)
            fmaps.append(fm)
        return scores, fmaps


    def try_load_official_pretrained(self, path, log=print):
        """可选：尝试从官方 checkpoint 加载判别器；失败绝不阻断训练。

        当前 UnivNet MPD+MRD 与官方判别器结构不同，通常只会匹配到少量键；
        该文件只是提供安全入口，不改变结构，也不要求成功。
        """
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            sd = ckpt.get("model", {}).get("discriminator", {}) if isinstance(ckpt, dict) else {}
            own = self.state_dict()
            loaded, skipped, shape_skipped = 0, 0, 0
            for k, v in sd.items():
                if k in own and tuple(own[k].shape) == tuple(v.shape):
                    own[k] = v.to(dtype=own[k].dtype, device=own[k].device)
                    loaded += 1
                else:
                    skipped += 1
                    if k in own:
                        shape_skipped += 1
            self.load_state_dict(own, strict=True)
            report = {"loaded": loaded, "skipped": skipped, "shape_skipped": shape_skipped}
            log(f"[voc_disc] 官方判别器权重（可选）: {report}")
            return report
        except Exception as exc:
            log(f"[voc_disc][warn] 官方判别器权重加载失败，已忽略: {exc}")
            return {"loaded": 0, "skipped": 0, "shape_skipped": 0, "error": str(exc)}


class MultiPeriodDiscriminator(UnivNetDiscriminator):
    """仅多周期（可选轻量档）。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.res_discs = nn.ModuleList()

    def forward(self, wav):
        scores, fmaps = [], []
        for disc in self.period_discs:
            s, fm = disc(wav)
            scores.append(s)
            fmaps.append(fm)
        return scores, fmaps
