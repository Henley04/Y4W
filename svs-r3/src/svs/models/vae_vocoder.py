"""VAE-SiFiGAN 声码器后端（可导包装）。

上游：github.com/zodiac-18/VAE-SiFiGAN（MIT，Kenichi Ogita）。
预训练权重 20.68M：80 维 log-mel(dB) -> PosteriorEncoder(16 层 WaveNet) -> 30 维
latent z -> SiFiGAN decoder(sine(cf0), z, d) -> 24 kHz 波形。

与项目原有官方 SiFi-GAN 后端（`vocoder.SiFiGANGenerator`）共享**完全相同**的对外接口：
  forward(feat, f0_200, voicing_200, phase_state, noise) -> (wav, new_phase)
  infer_block(...) / forward_with_source(...) / load_pretrained(path) -> report
  trainable_params() / param_groups() / unfreeze_all() / reinit_first_layer()
因此 SVSSystem / 07 / 08 / smoke 无需改动调用签名。

关键口径（必须遵守，否则预训练先验失效）：
- feat 是 **80 维 log-mel(dB)**（librosa 口径 20*log10(clip(mel,1e-7))），不是
  torchaudio 对数功率 mel；由 01_extract_features 用 vendored FeatureExtractor 产出。
- 模型内部自带 logmsp_mean/logmsp_scale（checkpoint buffer）做标准化：(dB-mean)/scale。
- F0 必须是 **continuous F0**：清音帧按有声帧线性插值填充（VAE 官方 to_continuous_f0）。
- sine 激励用逐采样相位累加（与上游 sine_excitation 一致），支持 phase_state/noise
  以实现分块连续；推理用 posterior mean（确定性），训练用重参数采样。
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

# vendored 上游包加入 import 路径（相对本文件 ../../third_party/vaesifigan）
_THIRD_PARTY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "vaesifigan")
)
if _THIRD_PARTY not in sys.path:
    sys.path.insert(0, _THIRD_PARTY)

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def resolve_vae_checkpoint(path):
    """解析 VAE checkpoint 路径（审查 P0-3）。

    旧默认 ``/workspace/pretrained/vaesifigan/vaesifigan.pkl`` 是云端容器绝对路径，
    本机 base 配置构造即 FileNotFoundError。规则：
      - 绝对路径（含 ~ / $ENV 展开后）原样返回；
      - 相对路径优先按**仓库根**解析（配置与 cwd 无关，云端/本机一致）；
      - 仓库根找不到时退回 cwd 相对路径（保持旧调用语义）。
    """
    p = os.path.expanduser(os.path.expandvars(str(path)))
    if os.path.isabs(p):
        return p
    in_repo = os.path.join(_REPO_ROOT, p)
    if os.path.exists(in_repo):
        return os.path.abspath(in_repo)
    return os.path.abspath(p)


def continuous_f0(f0, voicing=None):
    """帧级 f0[B,T]：清音帧按有声帧线性插值填充 -> cf0[B,T]。

    与上游 `to_continuous_f0` 语义逐位对齐（G1a）：
    - 首尾未 voiced 段用首个/末个有声值填满（上游 cf0[:first]=f0[first]）；
    - 中间缺口 [a+1, c-1] 用 numpy.interp1d 等价的线性插值（含端点、不含重复）；
    - 全清音保持全 0；单个有声值整段填该值（上游 interp1d 退化为常数，实测=150Hz）。
    批2 修复：旧实现的 linspace(vals[p], vals[p+1], c-a-1) 端点错位（把位置 a 的值
    填到 a+1），实测与上游 max|Δ|=6.24Hz；单有声帧用 f0.mean() 把 0 算进去=0.75 而非 150。

    向量化实现：靠 torch.cummax 广播定位每个采样点的左右有声帧，避免 host-device 同步。
    """
    B, T = f0.shape
    v = (f0 > 0) if voicing is None else (voicing > 0.5)
    device, dtype = f0.device, f0.dtype
    idx = torch.arange(T, device=device, dtype=torch.long)
    out = torch.zeros_like(f0)

    for b in range(B):
        vi = v[b]
        n_voiced = int(vi.sum().item())
        if n_voiced == 0:
            continue  # 全清音：保持 0
        pos = torch.nonzero(vi, as_tuple=False).squeeze(-1)  # 有声位置 [N]
        vals = f0[b, pos]
        if n_voiced == 1:
            out[b] = vals[0]  # 单有声帧：整段常数（上游 interp1d 退化）
            continue
        # 首尾填充（上游：cf0[:pos[0]]=vals[0], cf0[pos[-1]:]=vals[-1]）
        first, last = int(pos[0].item()), int(pos[-1].item())
        out[b, :first] = vals[0]
        out[b, last:] = vals[-1]
        # 中间缺口：np.interp1d(pos, vals)(idx) 的逐段线性插值，向量化。
        # 对每个采样点 j∈[first,last]，找左有声锚 l=max{pos<=j}、右锚 r=min{pos>=j}。
        seg = torch.arange(first, last + 1, device=device, dtype=dtype)
        left = torch.searchsorted(pos.to(dtype), seg, right=True) - 1  # pos[left]<=seg
        left = left.clamp(0, n_voiced - 1)
        right = (left + 1).clamp(0, n_voiced - 1)
        lp, rp = pos[left], pos[right]
        lv, rv = vals[left], vals[right]
        denom = (rp - lp).clamp_min(1)
        interp = lv + (rv - lv) * (seg - lp.to(dtype)) / denom.to(dtype)
        out[b, first:last + 1] = interp
    return out


class VAESiFiGANWrapper(nn.Module):
    """把上游 VAESiFiGAN 包装成项目声码器接口（可导、支持 EMA/分块）。"""

    def __init__(self, cfg):
        super().__init__()
        from vaesifigan.models.vaesifigan import VAESiFiGAN

        self.cfg = cfg
        v = cfg.vocoder
        self.hop = int(cfg.audio.hop_length)
        self.sample_rate = int(getattr(v, "sample_rate", 24000))
        ckpt_path = resolve_vae_checkpoint(
            getattr(v, "vae_checkpoint", "pretrained/vaesifigan/vaesifigan.pkl"))
        self.ckpt_path = ckpt_path
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"[vae_sifigan] 预训练权重不存在: {ckpt_path}。"
                "请从 https://github.com/zodiac-18/VAE-SiFiGAN/releases 或 "
                "https://www.modelscope.cn/models/syxppp/SiFiGAN-model-stats "
                "下载 vaesifigan.pkl 到 pretrained/vaesifigan/（见 README）"
            )
        self.ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.core = VAESiFiGAN(**self.ckpt["config"])
        self.core.load_state_dict(self.ckpt["model"], strict=True)
        self.excitation = dict(self.ckpt["config"]["excitation"])
        self.dense_factors = tuple(float(x) for x in self.excitation["dense_factors"])
        self.sine_amp = float(self.excitation["sine_amp"])
        self.noise_amp = float(self.excitation["noise_amp"])
        scales = list(self.ckpt["config"]["decoder"]["upsample_scales"])
        self.cumulative_scales = []
        acc = 1
        for s in scales:
            acc *= int(s)
            self.cumulative_scales.append(acc)
        assert self.cumulative_scales[-1] == self.hop, (self.cumulative_scales, self.hop)
        self.num_mels = int(self.ckpt["config"]["features"]["num_mels"])
        self._loaded_params = {n for n, _ in self.core.named_parameters()}
        self._deterministic = True   # 推理用 posterior mean（确定性）；训练时由 07 调 set_deterministic(False) 做重参数采样
        self._latent_stats = None    # 训练重参数路径缓存 (mean, logs)，供 KL-to-prior 锚定

        # 批1 指纹断言（①A 单一真源）：config/vae_stats.json 的 mean/scale 必须与
        # checkpoint buffer 逐位一致，且记录的 sha256 必须等于当前权重文件。
        # 不一致直接报错退出——防止换 checkpoint 后声学损失与声码器归一化静默失配。
        self._assert_stats_consistency(cfg)

    def _assert_stats_consistency(self, cfg):
        d = getattr(cfg, "data", None)
        if d is None:
            return
        recorded_sha = getattr(d, "vae_ckpt_sha256", "")
        if not recorded_sha:
            return  # 未加载 stats.json（如 smoke），跳过断言
        import hashlib
        h = hashlib.sha256()
        with open(self.ckpt_path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        actual_sha = h.hexdigest()
        if actual_sha != recorded_sha:
            raise RuntimeError(
                f"[vae_sifigan] checkpoint sha256 不匹配 config/vae_stats.json 记录！\n"
                f"  stats 记录: {recorded_sha}\n  实际权重:   {actual_sha}\n"
                "请用 scripts/export_vae_stats.py 重新导出统计量。"
            )
        mean = getattr(d, "vae_mean", None)
        scale = getattr(d, "vae_scale", None)
        if isinstance(mean, (list, tuple)) and isinstance(scale, (list, tuple)):
            m = torch.as_tensor(mean, dtype=torch.float32)
            s = torch.as_tensor(scale, dtype=torch.float32)
            bm = self.core.logmsp_mean.detach().cpu().float()
            bs = self.core.logmsp_scale.detach().cpu().float()
            if m.shape != bm.shape or s.shape != bs.shape:
                raise RuntimeError("[vae_sifigan] config/vae_stats.json 统计量维度与 checkpoint buffer 不符")
            dm = float((m - bm).abs().max())
            ds = float((s - bs).abs().max())
            if max(dm, ds) > 1.0e-6:
                raise RuntimeError(
                    f"[vae_sifigan] config/vae_stats.json 统计量与 checkpoint buffer 不一致: "
                    f"max|Δmean|={dm:.2e}, max|Δscale|={ds:.2e} (>1e-6)。"
                )

    # ---- F0 条件 ----
    def _dense_factors(self, cf0):
        """逐位对齐上游 dilated_factor（G1c）：上游用 float64 算 sr/df/f0。

        上游 features.py:163: f0 = np.where(f0==0, sr/df, f0); return sr/df/f0
        （cf0=0 时因子=1，不是 inf）。float64 计算避免 fp32 的 ~3e-5 精度差。
        """
        out = []
        c64 = cf0.to(torch.float64)
        for df, us in zip(self.dense_factors, self.cumulative_scales):
            denom = torch.where(c64 > 0, c64, torch.full_like(c64, self.sample_rate / df))
            d = (self.sample_rate / df) / denom.clamp_min(1.0e-5)
            out.append(d.to(cf0.dtype).repeat_interleave(us, dim=-1).unsqueeze(1))
        return out

    @staticmethod
    def _interp(f0_a, size):
        return F.interpolate(f0_a.unsqueeze(1), size=size, mode="linear",
                             align_corners=False).squeeze(1)

    def _sine_excitation(self, cf0, phase_state=None, noise=None, noise_seed=None,
                         sine_scale=1.0, noise_scale=1.0, breathiness=None):
        """逐采样正弦激励 + 噪声，与上游 `sine_excitation` 逐位对齐（G1b/G1c）。

        上游 (features.py:167):
            vuv = interpolate((f0>0), length)
            radians = (interpolate(f0.double(), length) / sr) % 1   # 按"圈数"取模
            sine = vuv * sin(cumsum(radians)*2π) * sine_amp
            amplitude = vuv*noise_amp + (1-vuv)*noise_amp/3
            src = sine + randn*amplitude
        关键：radians 先 %1 再 cumsum；wrapper 旧实现 cumsum 后才取模末值，正弦值等价
        但 phase_state 语义不同——批2 改为上游一致（G1c：%1 的位置）。

        cf0[B,T200] -> src[B,1,T*hop], new_phase[B]。phase_state 为上一块的
        cumsum 末值（弧度，已 %1*2π），new_phase 为当前块末值，供分块续接。
        确定性：noise_seed 非 None 时用独立 Generator 派生 noise（同 seed 逐位相同）；
        None 时退化为 torch.randn（训练/兼容）。
        breathiness：sine_scale/noise_scale 为逐帧 [B,T200] 或标量调制（默认 1.0=上游，
        G1d 要求置 1 时逐位等价上游）——这是激励域气声执行点（用户已确认）。
        """
        B, T = cf0.shape
        Ta = T * self.hop
        dev = cf0.device
        cf0_a = self._interp(cf0.to(torch.float64), Ta)              # [B,Ta] 对齐上游
        # 上游：radians = (interp(cf0)/sr) % 1，再 cumsum*2π
        radians = (cf0_a / float(self.sample_rate)) % 1.0
        phase_acc = torch.cumsum(radians, dim=-1) * (2.0 * math_pi())
        if phase_state is not None:
            phase_acc = phase_acc + phase_state[:, None].to(torch.float64)
        new_phase = torch.remainder(phase_acc[:, -1], 2.0 * math_pi()).detach().clone()
        sine = torch.sin(phase_acc).to(cf0.dtype) * self.sine_amp
        if noise is None:
            if noise_seed is None:
                noise = torch.randn(B, Ta, device=dev, dtype=cf0.dtype)
            else:
                g = torch.Generator(device=dev).manual_seed(int(noise_seed))
                noise = torch.randn(B, Ta, device=dev, dtype=cf0.dtype, generator=g)
        elif noise.shape[-1] == T:
            noise = noise.repeat_interleave(self.hop, dim=-1)
        if noise.shape[-1] != Ta:
            raise ValueError(f"noise 长度须为 Taudio={Ta} 或帧长={T}，实际 {noise.shape[-1]}")
        vuv = self._interp((cf0 > 0).to(cf0.dtype), Ta)
        amplitude = vuv * self.noise_amp + (1.0 - vuv) * self.noise_amp / 3.0
        # breathiness 逐帧调制（置 1.0 时完全退化为上游，G1d）。
        # sine/amplitude 均为 [B,Ta] 采样点级；张量调制 [B,T] 帧级需插值到 [B,Ta] 后
        # 直接相乘——不要 unsqueeze(1)（那会变成 [B,1,Ta] 与 [B,Ta] 广播成 [B,B,Ta]）。
        def _to_audio_scale(x):
            if torch.is_tensor(x):
                if x.dim() == 0:
                    return x.to(device=dev, dtype=cf0.dtype)  # 0 维标量张量（breathiness_scales(标量)）
                if x.dim() == 1 and x.shape[-1] == B:
                    # 审查 P2-1：apply_controls(controls=[B,5]) → breathiness_scales
                    # 返回 [B]（逐样本标量）。旧代码只认 {T,Ta}，B 两者都不等 → ValueError。
                    # 逐样本 [B] 广播到采样点级 [B,Ta]（每行常数）。
                    return x.to(device=dev, dtype=cf0.dtype).view(B, 1).expand(B, Ta)
                if x.shape[-1] == T:
                    return self._interp(x.to(device=dev, dtype=cf0.dtype), Ta)  # [B,Ta]
                if x.shape[-1] == Ta:
                    return x.to(device=dev, dtype=cf0.dtype)                     # [B,Ta]
                raise ValueError(f"调制张量长度须为 T={T} 或 Ta={Ta} 或 B={B}，实际 {x.shape[-1]}")
            return x  # 标量
        if not isinstance(sine_scale, float) or sine_scale != 1.0:
            sine = sine * _to_audio_scale(sine_scale)
        if not isinstance(noise_scale, float) or noise_scale != 1.0:
            amplitude = amplitude * _to_audio_scale(noise_scale)
        src = sine * vuv + noise * amplitude
        # 专家修正（2026-12-16）：等功率气声混合（替代线性混合导致的 3dB 掉功率）。
        # breathiness ∈ [0,1]，+1 → 80% 噪声占比；theta=(π/2)*0.8*b；
        # src' = cos(theta)*src + sin(theta)*noise_norm（噪声按 src RMS 归一）。
        # breathiness=None 或 0 时完全跳过，保持与上游逐位一致（G1d）。
        if breathiness is not None:
            b = _to_audio_scale(breathiness)
            if torch.is_tensor(b):
                active = bool((b != 0).any())
            else:
                active = float(b) != 0.0
            if active:
                # P1 修复（2026-12-16）：标量路径必须转成 0 维张量，否则下方
                # torch.cos(theta)/torch.sin(theta) 收到 Python float 直接 TypeError
                # （08_infer --breathiness 0.5 / 12_control_benchmark 崩溃根因）。
                # 数学等价：clamp 与 ×0.8 运算不变，仅载体 float→0 维张量，广播语义相同；
                # 零位（b==0）在上方 active 判定已整体跳过，逐位恒等不受影响。
                b = (b.clamp(0.0, 1.0) if torch.is_tensor(b)
                     else torch.as_tensor(max(0.0, min(1.0, float(b))),
                                          dtype=src.dtype, device=src.device)) * 0.8
                theta = (0.5 * math_pi()) * b
                src_rms = src.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                noise_rms = noise.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                noise_norm = noise * (src_rms / noise_rms)
                src = torch.cos(theta) * src + torch.sin(theta) * noise_norm
        return src.unsqueeze(1), new_phase.to(cf0.dtype)

    # ---- 主前向 ----
    def forward_with_source(self, feat, f0_200, voicing_200, phase_state=None, noise=None,
                            deterministic=None, noise_seed=None, feat_domain="dB",
                            sine_scale=1.0, noise_scale=1.0, breathiness=None):
        """返回 (wav[B,1,T*hop], source_excitation[B,1,T*hop], new_phase[B])。

        feat_domain（批2 显式枚举，禁用裸布尔）：
          - "dB"（默认）：feat 是 80维 log-mel(dB)，内部做 (dB-mean)/scale；
          - "normalized"：feat 已是归一化域（Stage-J pred-mel 微调用），跳过内部归一化。
          范围哨兵：domain="normalized" 但 feat.min()<-50 直接报错（dB 域典型 -140..30，
          归一化域 ±8σ，两分布几乎不重叠，能挡住绝大多数传错）。
        """
        B, C, T = feat.shape
        Ta = T * self.hop
        if C != self.num_mels:
            raise ValueError(f"[vae_sifigan] feat 须为 {self.num_mels} 维 logmsp(dB)，实际 {C}")
        if feat_domain not in ("dB", "normalized"):
            raise ValueError(f"[vae_sifigan] feat_domain 须为 'dB'|'normalized'，实际 {feat_domain!r}")
        if feat_domain == "normalized" and bool((feat < -50.0).any()):
            raise ValueError(
                f"[vae_sifigan] feat_domain='normalized' 但 feat.min()={float(feat.min()):.1f}<-50，"
                "疑似把 dB 域张量当归一化域传入（会双重归一化）。请改用 feat_domain='dB'。")

        # 形状健壮性（审查代码#4）：先去掉 [B,1,T'] 的通道维，再按 T 插值。
        # 旧顺序对 3D 输入先走 _interp（内部 unsqueeze 成 4D），F.interpolate
        # 的 size=int 会广播到 H/W 两维，产生 [B,1,T,T] 或直接报错。
        if f0_200.dim() == 3:
            f0_200 = f0_200.squeeze(1)
            voicing_200 = voicing_200.squeeze(1)
        if f0_200.shape[-1] != T:
            f0_200 = self._interp(f0_200, T)
            voicing_200 = self._interp(voicing_200, T)
        cf0 = continuous_f0(f0_200, voicing_200)
        src, new_phase = self._sine_excitation(
            cf0, phase_state=phase_state, noise=noise, noise_seed=noise_seed,
            sine_scale=sine_scale, noise_scale=noise_scale, breathiness=breathiness)
        d = self._dense_factors(cf0)

        # 入口标准化：fp32 计算（G：AMP fp16 下 mel 标准化必须 fp32，避免半精度溢出/量化）。
        # 批1 ②B：模块边界说 dB——默认路径 feat 是 dB，这里归一化一次。
        if feat_domain == "dB":
            mean = self.core.logmsp_mean.to(device=feat.device, dtype=torch.float32).view(1, C, 1)
            scale = self.core.logmsp_scale.to(device=feat.device, dtype=torch.float32).view(1, C, 1)
            mel = (feat.float() - mean) / scale
        else:
            mel = feat.float()
        mean_z, logs_z = self.core.encoder(mel)
        det = self._deterministic if deterministic is None else deterministic
        if det:
            z = mean_z
        else:
            z = mean_z + torch.randn_like(mean_z) * torch.exp(logs_z)
        # 审查代码#2：重参数采样时把 (mean, logvar) 暴露给训练损失做 KL-to-prior
        # 锚定，防止 logs 分支无约束漂移（否则 z 方差可任意放大/收缩）。仅在非
        # 确定性训练路径记录，推理（det=True）清 None 不产生额外张量。
        self._latent_stats = (mean_z, logs_z) if not det else None
        wav, excitation = self.core.decoder(src, z, d)
        # 批2：长度必须严格相等，禁止 pad/truncate 静默兜底（掩盖上游契约漂移）
        if wav.shape[-1] != Ta:
            raise RuntimeError(
                f"[vae_sifigan] 解码器输出长度 {wav.shape[-1]} != T*hop={Ta}；"
                "上游契约已变，请检查 upsample_scales/hop 配置")
        return wav, excitation, new_phase

    def forward(self, feat, f0_200, voicing_200, phase_state=None, noise=None,
                deterministic=None, noise_seed=None, feat_domain="dB",
                sine_scale=1.0, noise_scale=1.0, breathiness=None):
        wav, _, new_phase = self.forward_with_source(
            feat, f0_200, voicing_200, phase_state=phase_state, noise=noise,
            deterministic=deterministic, noise_seed=noise_seed, feat_domain=feat_domain,
            sine_scale=sine_scale, noise_scale=noise_scale, breathiness=breathiness)
        return wav, new_phase

    def infer_block(self, feat, f0_200, voicing_200, phase_state=None, noise=None,
                    noise_seed=None, feat_domain="dB", sine_scale=1.0, noise_scale=1.0,
                    breathiness=None):
        return self.forward(feat, f0_200, voicing_200, phase_state=phase_state,
                            noise=noise, deterministic=True, noise_seed=noise_seed,
                            feat_domain=feat_domain, sine_scale=sine_scale,
                            noise_scale=noise_scale, breathiness=breathiness)

    # ---- 预训练 / 参数接口（与 SiFiGANGenerator 对齐）----
    def load_pretrained(self, path=None, log=print):
        """权重已在 __init__ 从 checkpoint 载入；这里支持显式重载并返回报告。"""
        path = path or self.ckpt_path
        if path != self.ckpt_path:
            ck = torch.load(path, map_location="cpu", weights_only=True)
            self.core.load_state_dict(ck["model"], strict=True)
            self.ckpt = ck
        n = sum(1 for _ in self.core.state_dict())
        log(f"[vae_sifigan] 预训练已加载: {n} 张量（{sum(p.numel() for p in self.core.parameters()):,} 参数）")
        return {"loaded": n, "skipped": 0, "shape_skipped": 0, "loaded_keys": [],
                "base_frozen": False}

    def reinit_first_layer(self):
        """VAE 输入域与预训练一致（80 维 dB），无需重初始化第一层——保留接口为空操作。"""
        print("[vae_sifigan] reinit_first_layer: VAE 输入域与预训练一致，跳过")

    def trainable_params(self, first_layer_reinit: bool = True):
        self._sync_requires_grad(list(self.core.parameters()))
        return [p for p in self.core.parameters() if p.requires_grad]

    def _sync_requires_grad(self, params):
        keep = {id(p) for p in params}
        for p in self.core.parameters():
            p.requires_grad_(id(p) in keep)

    def param_groups(self, first_layer_reinit: bool = True):
        """{'source': PosteriorEncoder 参数, 'filter': decoder 参数}，供 07 分层 LR。"""
        params = self.trainable_params(first_layer_reinit)
        enc = set(id(p) for p in self.core.encoder.parameters())
        source = [p for p in params if id(p) in enc]
        filt = [p for p in params if id(p) not in enc]
        return {"source": source, "filter": filt}

    def unfreeze_all(self):
        for p in self.core.parameters():
            p.requires_grad_(True)
        return self

    def set_deterministic(self, flag: bool):
        self._deterministic = bool(flag)

    def kl_anchor_loss(self, valid_len=None):
        """审查代码#2：重参数采样下 z~N(mean, exp(logs)^2) 的 KL-to-prior。

        标准 VAE 锚定 KL(N(mu,σ²)||N(0,1)) = 0.5·Σ(μ²+σ²−1−2·logσ) 的 batch 均值。
        只在训练（set_deterministic(False)）后有 `_latent_stats`；推理路径返回 None，
        调用方据此跳过。这样 encoder 的 logs 半支不再恒零、也不会无约束漂移。

        第七轮审查 Q12（minor）：`valid_len`（帧级 [B]，200Hz）给定时排除 padding 帧，
        与 mel/adv 的逐条截断同口径。mu/logs 为 [B, C, T]，帧维是 dim=-1。
        不传则保持旧行为（全帧均值），兼容旧调用。
        """
        stats = getattr(self, "_latent_stats", None)
        if stats is None:
            return None
        mu, logs = stats
        kl = 0.5 * (mu.pow(2) + (2.0 * logs).exp() - 1.0 - 2.0 * logs)
        if valid_len is None:
            return kl.mean()
        T = kl.shape[-1]
        idx = torch.arange(T, device=kl.device)[None, :]
        mask = (idx < valid_len.to(kl.device).reshape(-1, 1)[:, :]).reshape(-1, 1, T)
        return (kl * mask).sum() / (mask.sum() * kl.shape[1] + 1e-8)


def math_pi():
    import math
    return math.pi


# 与 vocoder.py 对齐的别名
SVSGenerator = VAESiFiGANWrapper
