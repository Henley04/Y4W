"""共享声学解码器：全 200Hz 主干 + 高速支路 -> feat_dim 维声学特征。

审查 P0-1：默认训练/部署路径均为 `forward_200`（content 已是 200Hz）；
50Hz 主干 + `upsample` 的 legacy `forward` 仅保留兼容旧 state_dict。

当前默认（VAE-SiFiGAN 方案）：feat_dim=80，输出 80 维 log-mel(dB)，作为 VAE 声码器输入域；
bap_dim=0，分组初始化退化为 bias 清零。

批1 P0-1/P0-2 域契约：
- 输出头（low_feat/high_feat/upsample.conv）act=False（无界线性），避免 SiLU 下界 -0.557
  与 dB 目标 [-140,-1.8] 不相交导致训练卡死。
- 解码器内部在【归一化域】预测：feat_norm ∈ O(1)，良态、各 per-band 已配平；
  forward 末端精确反归一化 pred_dB = feat_norm*scale + mean 对外输出（②B：模块边界说 dB）。
- mean/scale 来自单一真源 config/vae_stats.json（checkpoint 同源），注册为 buffer 随 ckpt 走。
  缺省 0/1 时退化为恒等（兼容无 stats 的旧 ckpt；部署路径由 build(deploy=True) 拦截）。
历史 A 路线（bap_dim>0）：输出 43 维 WORLD mcep+bap，bap 通道分组初始化避免被 mcep 梯度淹没。
参考音色以冻结编码器得到的向量经小投影 + FiLM 注入；F0/清浊显式注入高速支路。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import ConvNorm, ResBlock1D, Upsample1D, FiLM, f0_to_semitone
from .style_condition import StyleCondition
from .timbre import TimbreAdapter
from .aux_heads import ShortTimeAuxHead
from .mel_refiner import MelDetailRefiner


class AcousticDecoder(nn.Module):
    def __init__(self, cfg, feat_dim: int):
        super().__init__()
        m = cfg.model
        c = m.dec_dim
        self.feat_dim = feat_dim
        self.mcep_dim = int(getattr(m, "mcep_dim", feat_dim))
        self.bap_dim = int(getattr(m, "bap_dim", 0))
        # VAE logmsp(dB) 归一化统计量（单一真源 config/vae_stats.json，与 checkpoint 同源）。
        # 注册为 buffer 随 state_dict 持久化；缺省 0/1 退化为恒等（兼容旧 ckpt）。
        d = getattr(cfg, "data", None)
        mean = getattr(d, "vae_mean", 0.0) if d is not None else 0.0
        scale = getattr(d, "vae_scale", 1.0) if d is not None else 1.0
        if not isinstance(mean, (list, tuple)) or len(mean) != feat_dim:
            mean = [0.0] * feat_dim
        if not isinstance(scale, (list, tuple)) or len(scale) != feat_dim:
            scale = [1.0] * feat_dim
        self.register_buffer("feat_mean", torch.as_tensor(mean, dtype=torch.float32).view(1, feat_dim, 1))
        self.register_buffer("feat_scale", torch.as_tensor(scale, dtype=torch.float32).view(1, feat_dim, 1))
        self.spk_proj = nn.Sequential(nn.Linear(m.spk_dim, c), nn.SiLU(), nn.Linear(c, c))
        self.low_blocks = nn.ModuleList(
            [
                ResBlock1D(c, m.res_kernel, (1, 3), m.res_dropout, film_dim=c)
                for _ in range(m.n_resblocks)
            ]
        )
        # 第四轮专家建议（架构定型）：延迟音色注入——前一半 low block 只做内容/发音，
        # 从第 speaker_inject_at_low_block 块（1-based）起才注入 Speaker FiLM。
        # 默认 6 块 -> 第 4 块起（前 3 内容，后 3 音色）；2 块 smoke -> 第 2 块起。
        n_low = len(self.low_blocks)
        raw_inj = getattr(m, "speaker_inject_at_low_block", None)
        if raw_inj is None:
            inj = n_low // 2 + 1          # 未配置：中点后注入（6 块 -> 4）
        else:
            inj = int(raw_inj)
            if inj <= 0:
                inj = 1                   # 显式 0/负数：全部 low block 注入（旧行为）
        self.speaker_inject_at = max(1, min(int(inj), max(1, n_low)))
        # 注入点之前的 FiLM 永远不会被前向消费（内容专属层），冻结其参数避免
        # 空占 optimizer/AdamW 状态与误导参数量。
        for i, block in enumerate(self.low_blocks):
            if (i + 1) < self.speaker_inject_at and getattr(block, "film", None) is not None:
                for p_film in block.film.parameters():
                    p_film.requires_grad_(False)
        # 低速基底在 feat_dim 空间上采样（80维 mel 或历史 43维 mcep+bap 基底 + 残差相加）
        # 只用 upsample 一个名字，避免同一模块以两个名字注册进 state_dict
        # 造成 base_upsample.* / upsample.* 双份键与加载歧义。
        # act=False：输出上采样路径去 SiLU，保留无界（P0-1）。
        # 审查 P0-1：Step1/2/3/部署现统一走 forward_200，本模块在**新路径中不使用**；
        # 仅 legacy forward（50Hz 主干）与旧 state_dict 兼容保留（死配置，P2-7 同类）。
        self.upsample = Upsample1D(feat_dim, feat_dim, m.ds_factor, m.res_kernel, act=False)

        # 高速支路条件编码：F0 半音(归一化)、清浊、一阶差分 -> 3 通道
        # 批4a：输出层 act=False（无界），使 F0 delta 的下行调制不被 SiLU 下界
        # (-0.557) 钳制——可控性要求负向下行能被表达。隐藏层保留 SiLU 非线性。
        self.f0_cond = nn.Sequential(
            ConvNorm(3, m.high_dim, 5),
            ConvNorm(m.high_dim, 3, 5, act=False),
        )
        self.high_blocks = nn.ModuleList(
            [
                ResBlock1D(m.high_dim, m.high_kernel, (1, 2), 0.0, film_dim=3)
                for _ in range(m.high_layers)
            ]
        )
        self.high_in = ConvNorm(c, m.high_dim, 5)

        # 输出：50Hz 基底投影到 feat_dim -> 上采样；200Hz 残差投影到 feat_dim；相加
        # act=False：输出头无界线性，在归一化域预测（P0-1）。隐藏层仍保留 SiLU。
        self.low_feat = ConvNorm(c, feat_dim, m.res_kernel, act=False)
        self.high_feat = ConvNorm(m.high_dim, feat_dim, m.res_kernel, act=False)
        self._group_init(self.low_feat)
        self._group_init(self.high_feat)

        # 批4c：边界头挂 200Hz 高速支路 h2（high_dim），推理路径不使用。
        # 旧 50Hz 边界头在 LyricEntry.boundary_head，保留兼容；新训练路径走此头。
        self.boundary_head = nn.Sequential(
            ConvNorm(m.high_dim, m.high_dim, 5), nn.Conv1d(m.high_dim, 1, 1)
        )

        # tension 第6旋钮：学习式 FiLM 控制层（ControlNet 式零初始化）。
        # 默认关闭（use_style_condition=false）；开启后加载 Step3 权重瞬间输出不变。
        self.use_style_condition = bool(getattr(m, "use_style_condition", False))
        if self.use_style_condition:
            self.style = StyleCondition(cfg, c, m.high_dim)
        else:
            self.style = None

        self.use_uncertainty = bool(m.use_uncertainty)
        if self.use_uncertainty:
            self.unc_head = nn.Sequential(
                ConvNorm(m.high_dim, m.high_dim, 5), nn.Conv1d(m.high_dim, 1, 1)
            )
        # 专家建议 2026-12-16：短时辅助头（分带/RMS/谱通量；默认由 train.use_short_loss 开启）
        self.use_short_aux = bool(getattr(m, "use_short_loss", False))
        self.short_head = ShortTimeAuxHead(m.high_dim) if self.use_short_aux else None
        # 专家最优解：低秩音色残差 Adapter（默认关闭，训练音色阶段再开）
        self.use_timbre_adapter = bool(getattr(m, "use_timbre_adapter", False))
        if self.use_timbre_adapter:
            self.timbre = TimbreAdapter(
                feat_dim, m.spk_dim, m.high_dim,
                hidden=int(getattr(m, "timbre_hidden", 96)),
                rank=int(getattr(m, "timbre_rank", 32)))
        else:
            self.timbre = None

        # 第五轮专家建议 3.3：零初始化 Mel Detail Refiner（默认关闭，不影响既有回归门）。
        # 在归一化域 feat_norm 上施加残差，再统一反归一化到 dB；初始逐位恒等。
        mr_cfg = getattr(m, "mel_refiner", None)
        self.use_mel_refiner = bool(mr_cfg and getattr(mr_cfg, "enabled", False))
        self.mel_refiner = None
        if self.use_mel_refiner:
            dil = getattr(mr_cfg, "dilation", [1, 2])
            if isinstance(dil, (int, float)):
                dil = [int(dil)]
            self.mel_refiner = MelDetailRefiner(
                feat_dim, m.high_dim,
                dim=int(getattr(mr_cfg, "dim", 128)),
                blocks=int(getattr(mr_cfg, "blocks", 2)),
                kernel_size=int(getattr(mr_cfg, "kernel_size", 5)),
                dilation=[int(x) for x in dil] or [1, 2],
                dropout=float(getattr(mr_cfg, "dropout", 0.05)),
                zero_init_output=bool(getattr(mr_cfg, "zero_init_output", True)),
                event_gate=bool(getattr(mr_cfg, "event_gate", True)),
            )

    def compile_singer(self, spk_emb):
        """静态音色编译（专家 Round 3 / Round 1）：预计算 spk_proj 与低主干静态 FiLM。

        同一歌手在一次渲染/多次编辑中这些量不变；`infer(compiled_singer=...)` 直接
        复用，避免重复跑音色投影与所有低主干 FiLM MLP（高支路 F0 条件是逐帧的，不编译）。
        """
        cond_spk = self.spk_proj(spk_emb)
        low_films = []
        for i, block in enumerate(self.low_blocks):
            if (i + 1) >= self.speaker_inject_at and getattr(block, "film", None) is not None:
                low_films.append(block.film.precompute(cond_spk))
            else:
                low_films.append(None)
        return {"spk_emb": spk_emb, "cond_spk": cond_spk,
                "low_films": tuple(low_films),
                "speaker_inject_at": self.speaker_inject_at}

    def _group_init(self, conv: ConvNorm):
        """bap 通道用小尺度初始化，避免训练初期被 mcep 的大梯度淹没。

        P0-3 修复：ConvNorm 内部是 weight_norm 包装的 Conv1d，`conv.conv.weight`
        是由 weight_g/weight_v 现算出的非叶子张量，就地 mul_ 只改临时副本（静默无效）。
        weight_norm 的缩放量就是 weight_g，直接缩放它才真正生效。
        """
        with torch.no_grad():
            inner = conv.conv
            g = getattr(inner, "weight_g", None)
            if 0 < self.bap_dim < inner.out_channels:
                if g is not None:
                    g[-self.bap_dim:].mul_(0.1)
                else:
                    inner.weight[-self.bap_dim:].mul_(0.1)
            if inner.bias is not None:
                inner.bias.zero_()

    @staticmethod
    def _condition(f0, voicing, target_len):
        if f0.dim() == 3:
            f0 = f0.squeeze(1)
        if voicing.dim() == 3:
            voicing = voicing.squeeze(1)
        if f0.shape[-1] != target_len:
            f0 = F.interpolate(f0.unsqueeze(1), size=target_len, mode="linear", align_corners=False).squeeze(1)
            voicing = F.interpolate(voicing.unsqueeze(1), size=target_len, mode="linear", align_corners=False).squeeze(1)
        semi = f0_to_semitone(f0) / 48.0
        delta = torch.zeros_like(semi)
        delta[..., 1:] = semi[..., 1:] - semi[..., :-1]
        # P1 修复：f0_to_semitone 把清音映射成 0，若不屏蔽，每个浊音起止处都会出现
        # |0 - 1.15| 量级的伪尖峰（正常八度差约 0.25），FiLM 会误学成音高剧变。
        # 只在"当前帧与前一帧都有声"的位置保留差分。
        prev_voiced = torch.zeros_like(voicing)
        prev_voiced[..., 1:] = voicing[..., :-1]
        voiced_pair = (voicing > 0.5) & (prev_voiced > 0.5)
        delta = delta * voiced_pair.to(delta.dtype)
        return torch.stack([semi, voicing, delta], dim=1)

    def forward(self, content, f0, voicing, spk_emb, return_unc=False, tension=None,
                base_spk_emb=None, timbre_strength=1.0, event_feats=None):
        B, C, T50 = content.shape
        T200 = T50 * self.upsample.factor
        cond_spk = self.spk_proj(spk_emb)
        h = content
        for i, block in enumerate(self.low_blocks):
            cond_i = cond_spk if (i + 1) >= self.speaker_inject_at else None
            h = block(h, cond=cond_i)
        # tension 慢变量 -> 50Hz 主干 FiLM（tension=None 或 0 时逐位恒等）
        if self.style is not None:
            h = self.style.apply_low(h, tension)
        # 50Hz 基底 -> feat_dim -> 上采样到 200Hz
        base = self.upsample(self.low_feat(h))                # [B, feat_dim, T200]
        assert base.shape[-1] == T200, (base.shape, T200)
        cond_f0 = self.f0_cond(self._condition(f0, voicing, T200))
        # 高速支路在 200Hz 上处理；h_event 是注入 F0 FiLM 之前的 F0-free 投影
        h2 = F.interpolate(h, scale_factor=self.upsample.factor, mode="nearest")
        h_event = self.high_in(h2)
        h2 = h_event
        for block in self.high_blocks:
            h2 = block(h2, cond=cond_f0)
        if self.style is not None:
            # tension 快变量 -> 200Hz 支路 FiLM
            h2 = self.style.apply_high(h2, tension)
        residual = self.high_feat(h2)                        # [B, feat_dim, T200]
        feat_norm = base + residual                          # 归一化域 O(1)，良态
        if self.timbre is not None:
            delta = self.timbre(h2, spk_emb, base_spk_emb, strength=timbre_strength)
            feat_norm = feat_norm + delta
        # 第五轮：零初始化 Mel Refiner（只读 F0-free 的 h_event + 显式事件列）。
        if self.mel_refiner is not None:
            feat_norm = self.mel_refiner(feat_norm, h_event, event_feats=event_feats)
        # 反归一化到 dB 对外（②B：模块边界说 dB）。fp32 精确仿射，往返无损。
        mean = self.feat_mean.to(dtype=feat_norm.dtype)
        scale = self.feat_scale.to(dtype=feat_norm.dtype)
        acoustic_db = feat_norm * scale + mean
        out = {"acoustic": acoustic_db, "acoustic_norm": feat_norm, "feature": h2}
        if return_unc and self.use_uncertainty:
            out["logvar"] = self.unc_head(h2)
        return out

    def forward_200(self, content200, f0_200, voicing_200, spk_emb,
                    return_boundary=False, return_unc=False, tension=None,
                    return_aux=False, base_spk_emb=None, timbre_strength=1.0,
                    compiled_singer=None, frame_mask=None, event_feats=None):
        """批4b：content 已是 200Hz 帧级条件（low_feat 上移到 200Hz）。

        与 forward 的区别：不再对 50Hz 基底做 upsample、high 支路不再插值；
        low_feat 直接投影 200Hz content，high_feat 残差同长度相加。
        输出域契约与 forward 完全一致（内部 normalized，对外 dB）。

        frame_mask（2026-12-17）：[B,1,T] 1=有效帧（或 bool）。变长 batch 里短样本
        的 padding 帧若放任卷积 bias/FiLM beta 产生非零激活，会经卷积感受野回灌
        到有效区末尾（实测最后 ~50 帧与单样本推理不一致）。传入 mask 后每一层都把
        padding 输出乘 0，等价于单样本推理的零 padding；None 时与旧行为逐位一致。
        """
        B, C, T200 = content200.shape
        if compiled_singer is not None:
            if compiled_singer.get("spk_emb") is not None:
                # 编译结果与 cond_spk/low_films 同源；忽略调用方另传的 spk_emb 以免错配
                spk_emb = compiled_singer["spk_emb"]
            elif spk_emb is None:
                spk_emb = compiled_singer.get("spk_emb")
            cond_spk = compiled_singer.get("cond_spk")
            low_films = compiled_singer.get("low_films")
            if cond_spk is None:
                cond_spk = self.spk_proj(spk_emb)
                low_films = None
        else:
            cond_spk = self.spk_proj(spk_emb)
            low_films = None
        # content200: [B, C, T200]，C 需等于 dec_dim（score_encoder.d_model 投影后）
        m = None
        if frame_mask is not None:
            m = frame_mask.to(device=content200.device, dtype=content200.dtype)
            if m.dim() == 2:
                m = m.unsqueeze(1)
            if m.shape[-1] != T200:
                if m.shape[-1] > T200:
                    m = m[..., :T200]
                else:
                    m = F.pad(m, (0, T200 - m.shape[-1]))
        h = content200 * m if m is not None else content200
        for i, block in enumerate(self.low_blocks):
            use_spk = (i + 1) >= self.speaker_inject_at
            gb = low_films[i] if (low_films is not None and use_spk) else None
            cond_i = cond_spk if use_spk else None
            h = block(h, cond=cond_i, film_gb=gb, mask=m)
        if self.style is not None:
            h = self.style.apply_low(h, tension)
            if m is not None:
                h = h * m
        base = self.low_feat(h, mask=m)       # [B, feat_dim, T200]，无 upsample
        assert base.shape[-1] == T200, (base.shape, T200)
        cond_in = self._condition(f0_200, voicing_200, T200)
        # f0_cond 是 ConvNorm 的 Sequential；逐层传 mask，避免 padding 帧经 bias 回灌。
        for layer in self.f0_cond:
            cond_in = layer(cond_in, mask=m)
        cond_f0 = cond_in
        # h_event = high_in(h) 是注入 F0 条件前的 F0-free 投影（内容/发音/事件+延迟音色），
        # 供 Mel Refiner 的 event_gate 与输入使用；h2 继续经 high_blocks 注入 F0 FiLM。
        h_event = self.high_in(h, mask=m)          # F0-free；不再 interpolate
        h2 = h_event
        for block in self.high_blocks:
            h2 = block(h2, cond=cond_f0, mask=m)
        if self.style is not None:
            h2 = self.style.apply_high(h2, tension)
            if m is not None:
                h2 = h2 * m
        residual = self.high_feat(h2, mask=m)
        feat_norm = base + residual
        extra = {}
        if self.timbre is not None:
            delta = self.timbre(h2, spk_emb, base_spk_emb, strength=timbre_strength)
            if m is not None:
                delta = delta * m
            feat_norm = feat_norm + delta
            extra["timbre_delta"] = delta
        # 第五轮：零初始化 Mel Refiner（归一化域残差，初始逐位恒等）。
        # 输入为 F0-free 的 h_event 与显式事件列 event_feats；不读 F0/voicing/时间控制轨。
        if self.mel_refiner is not None:
            feat_norm = self.mel_refiner(feat_norm, h_event, mask=m, event_feats=event_feats)
        mean = self.feat_mean.to(dtype=feat_norm.dtype)
        scale = self.feat_scale.to(dtype=feat_norm.dtype)
        acoustic_db = feat_norm * scale + mean
        out = {"acoustic": acoustic_db, "acoustic_norm": feat_norm, "feature": h2}
        out.update(extra)
        if return_boundary:
            # 批4c：边界头挂 h2（200Hz），输出 [B,T200] logits；padding 帧置 0。
            bl = self.boundary_head(h2)
            if m is not None:
                bl = bl * m
            out["boundary_logits"] = bl.squeeze(1)
        if return_unc and self.use_uncertainty:
            out["logvar"] = self.unc_head(h2)
        if return_aux and self.short_head is not None:
            out["short_aux"] = self.short_head(h2, mask=m)
        return out

    def infer(self, content, f0, voicing, spk_emb):
        """部署路径：不返回不确定度，不使用任何扩散/采样。"""
        return self.forward(content, f0, voicing, spk_emb, return_unc=False)["acoustic"]
