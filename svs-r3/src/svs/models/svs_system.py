"""系统组装：训练两入口 + 共享解码器(80维 log-mel) + VAE-SiFiGAN 声码器 + 判别器；部署只保留实时学生路径。

历史 A 路线（官方 SiFi-GAN + 43维 mcep+bap）通过 vocoder.arch=sifigan 保留兼容。
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .score_encoder import ScoreEncoder
from .entries import AudioEntry, LyricEntry
from .acoustic_decoder import AcousticDecoder
from .adversarial import EntryDiscriminator
from .vocoder import build_vocoder
from .discriminator import UnivNetDiscriminator
from .highfreq import HighFreqEnhancer
from .speaker_encoder import SelfSupervisedSpeakerEncoder
from svs.utils.cache import tensor_key
from svs.speaker.config import (
    ROUTE_LEGACY, ROUTE_PRETRAINED, get_speaker_cfg, resolve_repo_path,
    speaker_contract, validate_speaker_config,
)
from svs.speaker.projection import IdentityBridge
from svs.speaker.domain_adapter import SingingDomainAdapter


class ReferenceEncoder(nn.Module):
    """LEGACY 占位编码器（mel mean+std → Linear(160→64)+Tanh，~10K 参数）。

    已被 `SelfSupervisedSpeakerEncoder` 替换出 SVSSystem；仅保留类名供旧
    import/审计追溯，不再用于训练或部署。见 FINAL_PLAN §2 / §8.5。
    """

    def __init__(self, cfg, n_mels):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(n_mels * 2, cfg.model.spk_dim), nn.Tanh())

    def forward(self, ref_mel):
        mean = ref_mel.mean(dim=-1)
        std = ref_mel.std(dim=-1, unbiased=False)
        return self.proj(torch.cat([mean, std], dim=-1))


class SVSSystem(nn.Module):
    def __init__(self, cfg, n_phonemes=None, ssl_vocab=None):
        super().__init__()
        self.cfg = cfg
        n_phonemes = n_phonemes or cfg.data.n_phonemes
        ssl_vocab = ssl_vocab or cfg.data.ssl_vocab
        n_mels = cfg.audio.n_mels
        feat_dim = int(cfg.model.feat_dim)

        self.score_encoder = ScoreEncoder(cfg, n_phonemes)
        self.audio_entry = AudioEntry(cfg, ssl_vocab)
        self.lyric_entry = LyricEntry(cfg)
        self.decoder = AcousticDecoder(cfg, feat_dim)
        self.disc = EntryDiscriminator(cfg)          # 入口判别器（GRL）
        # 音色路线双轨（方案 E2-02）：legacy=旧自监督 256 维编码器（smoke/旧 ckpt）；
        # pretrained_external=冻结外部 192 维身份编码器（SVSSystem 不持有，外置 svs/speaker）
        # + IdentityBridge 192→spk_dim（等距投影 + 零初始化低秩残差，S0 可训）。
        self._setup_speaker(cfg, n_mels)
        self.vocoder = build_vocoder(cfg)            # A 路线：官方 SiFi-GAN
        self.voc_disc = UnivNetDiscriminator(cfg)    # 声码器对抗判别器
        hf_cfg = getattr(cfg, "highfreq", None)
        hf_enabled = bool(hf_cfg.get("enabled", False)) if hf_cfg is not None else False
        self.highfreq = HighFreqEnhancer(cfg) if hf_enabled else None  # v1.1 48k 旁路
        self.highfreq_trained = bool(self.highfreq.hf_trained) if self.highfreq is not None else False

    def _setup_speaker(self, cfg, n_mels: int):
        """按 ``speaker.route`` 构建音色条件模块；legacy 行为与旧版逐位一致。"""
        spk = get_speaker_cfg(cfg)
        route = str(spk.route)
        self.speaker_route = route
        self.spk_cfg = spk
        self.identity_contract = None
        if route == ROUTE_LEGACY:
            # FINAL_PLAN §2：256维自监督音色编码器替换统计池化占位；训练期解冻微调、
            # 部署期冻结导出（各训练脚本的 freeze 清单已含 spk_encoder）。
            self.spk_encoder = SelfSupervisedSpeakerEncoder(cfg, n_mels)
            self.identity_bridge = None
            self.domain_adapter = None
            return
        if route != ROUTE_PRETRAINED:
            raise ValueError(f"[SVSSystem] 未知 speaker.route={route!r}")
        spk = validate_speaker_config(cfg)
        self.spk_cfg = spk
        # pretrained_external：不构造旧自监督编码器（不产生随机初始化 spk_encoder.* 权重）
        self.spk_encoder = None
        bridge_cfg = spk.identity_bridge
        self.identity_bridge = IdentityBridge(
            in_dim=int(bridge_cfg.input_dim),
            out_dim=int(bridge_cfg.output_dim),
            rank=int(bridge_cfg.rank),
            residual_limit=float(bridge_cfg.max_delta_norm),
        )
        if not bool(bridge_cfg.get("trainable", True)):
            for p in self.identity_bridge.parameters():
                p.requires_grad_(False)
        self.domain_adapter = None
        if bool(spk.domain_adapter.enabled):
            ad = spk.domain_adapter
            self.domain_adapter = SingingDomainAdapter(
                dim=int(ad.dim),
                hidden=int(ad.hidden_dim),
                max_delta_norm=float(ad.max_delta_norm),
                zero_init_output=bool(ad.zero_init_output),
            )
            ckpt = resolve_repo_path(ad.get("checkpoint"))
            if ckpt:
                if not os.path.isfile(ckpt):
                    raise FileNotFoundError(f"[SVSSystem] domain_adapter checkpoint 不存在: {ckpt}")
                st = torch.load(ckpt, map_location="cpu", weights_only=True)
                if isinstance(st, dict) and "state_dict" in st and isinstance(st["state_dict"], dict):
                    st = st["state_dict"]
                self.domain_adapter.load_state_dict(st, strict=True)
            if bool(ad.freeze_during_acoustic_training):
                for p in self.domain_adapter.parameters():
                    p.requires_grad_(False)
        self.identity_contract = speaker_contract(cfg)

    def speaker_embedding(self, batch=None, ref_mel=None, ref_spk_raw=None):
        """统一音色条件入口（两条路线同一出口维度 spk_dim）。

        - legacy：``ref_mel [B,n_mels,T]`` → 旧自监督编码器 → spk_dim；
        - pretrained_external：``ref_spk_raw [B,192]``（预计算缓存/注册产物）→
          L2 归一化 → 可选 SingingDomainAdapter → IdentityBridge → spk_dim。
        """
        if self.speaker_route == ROUTE_LEGACY:
            if ref_mel is None and isinstance(batch, dict):
                ref_mel = batch.get("ref_mel")
            if ref_mel is None:
                raise ValueError("[speaker] legacy 路线需要 ref_mel")
            return self.spk_encoder(ref_mel)
        if ref_spk_raw is None and isinstance(batch, dict):
            ref_spk_raw = batch.get("ref_spk_raw")
        if ref_spk_raw is None:
            raise ValueError(
                "[speaker] speaker.route=pretrained_external 需要预计算 ref_spk_raw [B,192]；"
                "训练请先生成 speaker cache，推理请用 --ref-audio/--ref-embedding 注册")
        if not torch.is_tensor(ref_spk_raw):
            ref_spk_raw = torch.as_tensor(ref_spk_raw)
        raw = ref_spk_raw.float()
        if raw.ndim == 1:
            raw = raw.unsqueeze(0)
        dim = int(self.spk_cfg.model.embedding_size)
        if raw.ndim != 2 or raw.shape[1] != dim:
            raise ValueError(f"[speaker] ref_spk_raw 形状需为 [B,{dim}]，实际 {tuple(raw.shape)}")
        if not torch.isfinite(raw).all():
            raise ValueError("[speaker] ref_spk_raw 含 NaN/Inf")
        if bool((raw.norm(dim=-1) < 1e-6).any()):
            raise ValueError("[speaker] ref_spk_raw 存在零向量")
        raw = F.normalize(raw, p=2, dim=-1, eps=1e-8)
        if self.domain_adapter is not None:
            raw = self.domain_adapter(raw)
        return self.identity_bridge(raw)

    # ---------- 训练路径 A：音频入口 ----------
    def forward_audio(self, ssl_units, f0, voicing, spk_emb, return_unc=False):
        """legacy 50Hz 主干路径（decoder.forward + upsample）。

        审查 P0-1：此路径与 Step2/3/部署的 `forward_200` 不同构——同权重两路径
        L1 差 7.6×、RF 660ms vs 180ms、`decoder.upsample` 在部署路径梯度恒为 0。
        Step1 已改走 `forward_audio_200`，本方法仅为旧 ckpt/审计保留，勿用于新训练。
        """
        content = self.audio_entry(ssl_units)
        out = self.decoder(content, f0, voicing, spk_emb, return_unc=return_unc)
        out["content"] = content
        return out

    def forward_audio_200(self, ssl_units, f0, voicing, spk_emb,
                          target_frames=None, return_unc=False, return_aux=False,
                          base_spk_emb=None, timbre_strength=1.0, valid_len=None):
        """Step1 解码器预训练：音频入口 -> 200Hz content -> 同一条 decoder.forward_200。

        审查 P0-1 修复：把 50Hz 的 SSL content 上采样到 200Hz 再喂解码器，
        使 Step1（预算最大阶段）预训练出的 low_blocks/high_blocks 与 Step2/3/部署
        完全同构、可直接迁移；不再产生「upsample 训了却用不上」的死参数梯度。
        `decoder.upsample` 仅留在 legacy `forward` 路径兼容旧 state_dict。
        """
        mask50 = self._frame_mask_50(valid_len, ssl_units.shape[-1])
        content50 = self.audio_entry(ssl_units, mask=mask50)     # [B, dec_dim, T50]
        if target_frames is None:
            target_frames = int(content50.shape[-1] * int(self.cfg.model.ds_factor))
        content200 = F.interpolate(content50, size=target_frames, mode="nearest")
        out = self.decoder.forward_200(
            content200, f0, voicing, spk_emb, return_unc=return_unc,
            return_aux=return_aux, base_spk_emb=base_spk_emb,
            timbre_strength=timbre_strength,
            frame_mask=self._frame_mask_200(valid_len, target_frames))
        out["content"] = content200
        out["content_50"] = content50
        return out

    # ---------- 训练路径 B：歌词入口 ----------
    def forward_lyric(
        self, phn_id, phn_dur, note_pitch, f0, voicing, spk_emb,
        target_frames=None, use_pred_dur=False, return_boundary=False, return_unc=False,
        f0_override=None, voicing_override=None, score=None,
    ):
        """歌词入口前向。

        f0_override / voicing_override：允许调用方在**同一帧精度**上替换 F0 条件，
        避免 Step3 "先按真值解码一次、再按预测条件重解码" 的重复计算。

        score：可选，调用方已经算好的 `score_encoder` 输出。传入则直接复用，
        避免重复编码（重复编码不仅浪费算力，训练模式下两次 dropout 采样不同，
        会让"解码用的 F0"与"辅助损失监督的 F0"来自不同随机采样）。
        """
        if score is None:
            score = self.score_encoder(
                phn_id, phn_dur, note_pitch, target_frames=target_frames, use_pred_dur=use_pred_dur
            )
        if return_boundary:
            content, boundary_logits = self.lyric_entry(score["frame_hidden"], return_boundary=True)
        else:
            content = self.lyric_entry(score["frame_hidden"], return_boundary=False)
            boundary_logits = None
        f0_in = f0 if f0_override is None else f0_override
        vo_in = voicing if voicing_override is None else voicing_override
        out = self.decoder(content, f0_in, vo_in, spk_emb, return_unc=return_unc,
                           event_feats=score.get("event_feats"))
        out.update({"content": content, "boundary_logits": boundary_logits, "score": score})
        return out

    @staticmethod
    def _frame_mask_200(valid_len, total_frames):
        """[B] 有效帧数 -> [B,1,T] bool 掩码（True=有效）；valid_len=None 返回 None。"""
        if valid_len is None:
            return None
        vl = valid_len.reshape(-1, 1).to(torch.long)
        pos = torch.arange(int(total_frames), device=vl.device).unsqueeze(0)
        return (pos < vl).unsqueeze(1)

    @staticmethod
    def _frame_mask_50(valid_len, total_frames):
        """[B] 200Hz 有效帧数 -> 50Hz [B,1,T50] bool 掩码；覆盖任一有效 200Hz 帧即有效。"""
        if valid_len is None:
            return None
        ds = 4
        vl50 = ((valid_len.reshape(-1, 1).to(torch.long) + ds - 1) // ds)
        pos = torch.arange(int(total_frames), device=vl50.device).unsqueeze(0)
        return (pos < vl50).unsqueeze(1)

    def forward_lyric_200(self, phn_id, dur_frames200, note_pitch, f0_200,
                          voicing_200, spk_emb, return_boundary=True, use_pred_dur=False,
                          return_unc=False, f0_override=None, voicing_override=None,
                          score=None, target_frames=None, tension=None,
                          return_aux=False, base_spk_emb=None, timbre_strength=1.0,
                          valid_len=None):
        """批4c/全量200Hz：训练路径的 200Hz 歌词入口，边界头挂 decoder.h2（200Hz）。

        - boundary_logits 为 200Hz [B,T200]，标签由 boundary_target_200 构造；
        - Step1（音频入口预训练）不使用本路径，边界头天然关闭。
        - 全量200Hz Step3：与 forward_lyric 对齐的 score 复用 / F0 override 语义，
          保证 score_encoder 一步只前向一次，且解码条件与 aux 监督同源。
        """
        if score is None:
            score = self.score_encoder.forward_200(
                phn_id, dur_frames200, note_pitch, use_pred_dur=use_pred_dur,
                target_frames=target_frames)
        fmask = self._frame_mask_200(valid_len, score["frame_hidden"].shape[1])
        content = self.lyric_entry.infer(score["frame_hidden"], mask=fmask)
        f0_in = f0_200 if f0_override is None else f0_override
        vo_in = voicing_200 if voicing_override is None else voicing_override
        out = self.decoder.forward_200(
            content, f0_in, vo_in, spk_emb, return_boundary=return_boundary,
            return_unc=return_unc, tension=tension, return_aux=return_aux,
            base_spk_emb=base_spk_emb, timbre_strength=timbre_strength,
            frame_mask=fmask, event_feats=score.get("event_feats"))
        out.update({"content": content, "score": score})
        return out

    def lyric_acoustic_200(self, phn_id, dur_frames200, note_pitch, spk_emb,
                           use_pred_dur=False):
        """批4b：200Hz 细粒度时长 -> 200Hz 声学特征(dB)。

        dur_frames200: [B,L] 每个音素的 200Hz 帧数（5ms/帧）。返回 200Hz
        acoustic [B, feat_dim, T200] 与 score。这是时长编辑可控性（G7/G6）
        的直接可观测量：缩短音素 30ms（−6 帧）应使 mel 能量 onset 移动
        30±5ms。不依赖声码器权重，故门可在 CPU 合成数据上验证。
        """
        score = self.score_encoder.forward_200(
            phn_id, dur_frames200, note_pitch, use_pred_dur=use_pred_dur)
        content = self.lyric_entry.infer(score["frame_hidden"])  # [B, dec_dim, T200]
        out = self.decoder.forward_200(
            content, score["f0_pred"], score["voicing_pred"], spk_emb,
            event_feats=score.get("event_feats"))
        out["score"] = score
        out["content"] = content
        return out

    def _restore_training_flags(self, flags):
        for name, mod in self.named_modules():
            mod.train(flags.get(name, mod.training))

    def _cache_signature(self):
        """模型身份指纹：实例 id + 参数/缓冲版本号 + 设备（缓存失效依据）。

        专家审查 P1：缓存键只含输入会导致换模型/重载权重/换设备后静默命中旧结果。
        这里不复制权重数据，仅遍历参数/缓冲的 `_version`（in-place 更新/加载会递增），
        开销约数百个 Python 属性访问，远小于一次编码前向。
        """
        import hashlib as _hl
        h = _hl.sha1()
        h.update(str(id(self)).encode())
        for attr in ("score_encoder", "lyric_entry", "decoder", "spk_encoder",
                     "identity_bridge", "domain_adapter", "vocoder"):
            mod = getattr(self, attr, None)
            if mod is None:
                continue
            for n, p in mod.named_parameters():
                h.update(f"{attr}.{n}:{id(p)}:{getattr(p, '_version', 0)}:{p.device};".encode())
            for n, b in mod.named_buffers():
                h.update(f"{attr}.{n}:{id(b)}:{getattr(b, '_version', 0)}:{b.device};".encode())
        return h.hexdigest()

    def compile_singer(self, ref_mel=None, ref_spk_raw=None):
        """静态音色编译（专家 Round 3）：参考条件 → spk embedding + 预计算静态 FiLM。

        legacy: ``compile_singer(ref_mel)``；pretrained_external:
        ``compile_singer(ref_spk_raw=raw_192)``。返回 dict 可直接传给
        `infer(..., compiled_singer=...)`，也可交给 RenderCache 跨多次编辑复用。
        """
        flags = {n: m.training for n, m in self.named_modules()}
        try:
            self.eval()
            spk_emb = self.speaker_embedding(ref_mel=ref_mel, ref_spk_raw=ref_spk_raw)
            if hasattr(self.decoder, "compile_singer"):
                compiled = self.decoder.compile_singer(spk_emb)
            else:
                compiled = {"spk_emb": spk_emb}
            return compiled
        finally:
            self._restore_training_flags(flags)

    def infer(self, *args, **kwargs):
        """部署入口（保留原签名实现于 `_infer_impl`；外层精确保存/恢复各子模块训练态）。"""
        flags = {n: m.training for n, m in self.named_modules()}
        try:
            return self._infer_impl(*args, **kwargs)
        finally:
            self._restore_training_flags(flags)

    def _infer_impl(self, phn_id, phn_dur, note_pitch, ref_mel=None, f0=None, voicing=None,
              src_48k=None, src_sample_rate=None, seed=None, tension=None, controls=None,
              strict_pitch=False, use_pred_dur=False, f0_mode=None,
              cache=None, compiled_singer=None, strict_render=None, ref_spk_raw=None):
        """部署路径（全量200Hz）：乐谱 -> 80 维 log-mel(dB) -> VAE-SiFiGAN -> 可选 48k 高频旁路。

        phn_dur 按 200Hz 帧（5ms/帧）表达；dataset 已把落盘 ms 归一到 200Hz 帧。
        全量200Hz 后本方法与 infer_200 共用同一条 200Hz 实现，不再保留 50Hz 主干路径。

        src_48k 为可选源音频波形 [B,1,T]（有源模式借高频），src_sample_rate 为其
        文件头真实采样率（44.1k/24k/48k 均可）；不传则启用 enhancer 时走无源生成器模式。

        seed：可选，给声码器激励噪声注入确定性种子（noise 由本方法按 seed 派生后
        传给 vocoder.infer_block）。不传则保持原有随机噪声行为。注意：本方法只保证
        单次调用内确定性；跨段去重的相位/噪声切分由调用方的 phase_state/噪声流负责。
        controls：可选 dict，五个确定性 DSP 旋钮（energy/brightness/formant/vibrato/
        breathiness，signed [-1,1]，缺省 0），在 dB mel / F0 域施加。energy/brightness/
        formant 作用于 80 维 log-mel(dB)，vibrato 作用于 F0；breathiness 走声码器
        sine_scale/noise_scale 钩子（仅 vae_sifigan 后端支持，其它后端忽略该旋钮）。
        None 或全 0 时逐位恒等，保证既有部署行为不变。

        strict_pitch：严格模式（方案 §6「音高=谱面」）。True 时忽略 score 学到的
        F0 偏移，直接用展开到 200Hz 的谱面 note_pitch 构造 F0（A4=440 基准），
        使音高严格锁定谱面、无 ±2 半音的表达性偏移；颤音/滑音仍可由 controls.vibrato
        在推理期施加。False 保持既有行为。

        use_pred_dur：方案 §6「自动模式（预测时长作默认建议）」。True 时 score_encoder
        用学到的 dur_head 预测时长展开 200Hz，而非外部传入的 phn_dur；这使时长预测头
        在部署链路上真正被消费。False 保持既有 teacher-forced 行为。注意：部署通常仍需
        外部给定 phn_dur 作长度参照，预测时长会替换之。
        """
        # 第五轮 4.2 审查整改：duration 辅助头仅在 strict_render=false 且
        # auto_duration=true 时才允许进入展开；严格渲染恒用外部输入时长 d_user。
        tr_cfg = getattr(self.cfg, "train", None)
        strict_dur = (bool(getattr(tr_cfg, "strict_render_uses_input_duration", False))
                      if strict_render is None else bool(strict_render))
        auto_dur = bool(getattr(tr_cfg, "auto_duration", True))
        effective_pred_dur = bool(use_pred_dur) and (not strict_dur) and auto_dur

        # H2 部署硬失败：arch=vae_sifigan 且 VAE 统计量缺失 → raise（不静默回退 0/1）。
        # 训练/smoke 不走 infer()，故不受影响；08 的 build(deploy=True) 已在更早处拦截。
        from svs.utils.vae_stats import assert_vae_stats
        assert_vae_stats(self.cfg, context="SVSSystem.infer")
        self.eval()
        # 缓存必须绑定当前模型/权重版本/设备（专家审查 P1）：模型变化时自动失效。
        cache_owner = None
        if cache is not None:
            cache_owner = self._cache_signature()
            if hasattr(cache, "bind"):
                cache.bind(cache_owner)
        # L0 Singer Cache / 静态音色编译：命中缓存或显式传入 compiled_singer 时
        # 跳过 spk_encoder 与低主干 FiLM MLP 预计算。
        spk_emb = None
        if compiled_singer is None:
            singer_key = (tensor_key("singer", cache_owner, ref_mel, ref_spk_raw)
                          if cache is not None else None)
            if cache is not None:
                compiled_singer = cache.get_singer(singer_key)
            if compiled_singer is None:
                spk_emb = self.speaker_embedding(ref_mel=ref_mel, ref_spk_raw=ref_spk_raw)
                compiled_singer = (self.decoder.compile_singer(spk_emb)
                                   if hasattr(self.decoder, "compile_singer")
                                   else {"spk_emb": spk_emb})
                if cache is not None:
                    cache.put_singer(singer_key, compiled_singer)
        if spk_emb is None:
            spk_emb = compiled_singer["spk_emb"]
        # L1 Score Cache：乐谱未改（只换歌手/调旋钮/调颤音）时复用乐谱编码。
        score = None
        score_key = None
        if cache is not None:
            score_key = tensor_key("score", cache_owner, phn_id, phn_dur, note_pitch,
                                   bool(effective_pred_dur))
            score = cache.get_score(score_key)
        if score is None:
            score = self.score_encoder.forward_200(phn_id, phn_dur, note_pitch,
                                                   use_pred_dur=effective_pred_dur)
            if cache is not None:
                cache.put_score(score_key, score)
        if f0 is None:
            from .score_encoder import F0_MODE_CENTS, limit_f0_residual
            if strict_pitch or f0_mode == "strict":
                # 严格模式：直接用展开到帧级的谱面 MIDI 构造 F0，精确等于谱面。
                pf = score["pitch_frames"]
                f0 = torch.where(pf > 0,
                                 440.0 * 2.0 ** ((pf - 69.0) / 12.0),
                                 torch.zeros_like(pf))
            else:
                f0 = score["f0_pred"]
                if f0_mode in F0_MODE_CENTS:
                    # 专家建议 2026-12-16：Assisted/Natural 对学习式残差做硬钳制。
                    f0, _ = limit_f0_residual(f0, score["pitch_frames"],
                                              F0_MODE_CENTS[f0_mode])
        if voicing is None:
            voicing = score["voicing_pred"]
        content = self.lyric_entry.infer(score["frame_hidden"])
        # tension 第6旋钮：默认 None/0 逐位恒等；开启 StyleCondition 后注入学习式 FiLM。
        acoustic = self.decoder.forward_200(
            content, f0, voicing, spk_emb, tension=tension,
            compiled_singer=compiled_singer,
            event_feats=score.get("event_feats"))["acoustic"]
        if f0.shape[-1] != acoustic.shape[-1]:
            f0 = torch.nn.functional.interpolate(
                f0.unsqueeze(1), size=acoustic.shape[-1], mode="linear", align_corners=False
            ).squeeze(1)
            voicing = torch.nn.functional.interpolate(
                voicing.unsqueeze(1), size=acoustic.shape[-1], mode="linear", align_corners=False
            ).squeeze(1)
        # 五个确定性 DSP 旋钮：在 dB mel / F0 域施加（backend-agnostic 的前三个 +
        # vibrato 作用于 F0）；breathiness 走声码器激励钩子（仅 VAE 后端支持）。
        sine_scale = noise_scale = 1.0
        gain_db = 0.0
        if controls is not None:
            from svs.models.control_render import apply_controls
            if isinstance(controls, dict):
                cd = apply_controls(mel_db=acoustic, f0=f0, voicing=voicing,
                                    frame_rate=float(getattr(self.cfg.model, "high_rate", 200)),
                                    **controls)
            else:
                cd = apply_controls(mel_db=acoustic, f0=f0, voicing=voicing,
                                    frame_rate=float(getattr(self.cfg.model, "high_rate", 200)),
                                    controls=controls)
            acoustic = cd["mel_db"]
            f0 = cd["f0"]
            sine_scale, noise_scale = cd["sine_scale"], cd["noise_scale"]
            gain_db = float(cd.get("gain_db", 0.0)) if not torch.is_tensor(cd.get("gain_db", 0.0)) \
                else float(cd["gain_db"].item())
        noise = None
        if seed is not None:
            # 采样点长度 [B, T*hop] 最稳（forward_with_source 也接受帧长 [B, T]）
            hop = int(self.cfg.audio.hop_length)
            g = torch.Generator(device=acoustic.device).manual_seed(int(seed))
            noise = torch.randn(
                acoustic.shape[0], acoustic.shape[-1] * hop,
                generator=g, device=acoustic.device, dtype=acoustic.dtype,
            )
        # 专家建议 2026-12-16：VAE 后端优先走等功率 breathiness 参数（直接作用于
        # 激励混合），旧后端/旧签名回退 sine_scale/noise_scale；零位时逐位恒等。
        import inspect
        _params = inspect.signature(self.vocoder.infer_block).parameters
        _kw = {"noise": noise}
        if "breathiness" in _params:
            _kw["sine_scale"] = 1.0
            _kw["noise_scale"] = 1.0
            if controls is not None:
                if isinstance(controls, dict):
                    _kw["breathiness"] = controls.get("breathiness", 0.0)
                elif torch.is_tensor(controls):
                    _kw["breathiness"] = (controls[:, 4]
                                          if controls.dim() == 2 and controls.shape[1] >= 5
                                          else 0.0)
        elif "sine_scale" in _params:
            _kw["sine_scale"] = sine_scale
            _kw["noise_scale"] = noise_scale
        wav, _ = self.vocoder.infer_block(acoustic, f0, voicing, **_kw)
        if self.highfreq is not None:
            wav = self.highfreq(wav, src_48k, src_sample_rate=src_sample_rate)
        if gain_db != 0.0:
            # 专家建议 2026-12-16：波形域精确增益（Gain 与 Vocal Effort 分离）。
            wav = wav * (10.0 ** (gain_db / 20.0))
        return wav, acoustic

    def infer_phrased(self, phn_id, phn_dur, note_pitch, ref_mel=None, seed=None, tension=None,
                      controls=None, strict_pitch=False, use_pred_dur=False, f0_mode=None,
                      cache=None, compiled_singer=None, phrase_min_pause_sec=0.25,
                      phrase_breaks=None, return_info=False, ref_spk_raw=None):
        """乐句级确定性渲染（第四轮专家建议 Production 模式）。

        - 按谱面静音/换气（PAU/SIL/BR）或 `phrase_breaks`（音素边界切点）分成 Phrase；
        - 每个 Phrase 独立计算 ScoreEncoder/decoder/vocoder，相位从 0 开始；
        - 噪声种子只由【短语内容+全局 seed】决定，与 controls/tension/gain/绝对位置/
          是否启用缓存无关（中性恒等：None 与全 0 控制逐位一致；纯 gain 只缩放波形）；
        - 同一份 Phrase 契约下「无缓存整曲重渲染 == 缓存增量渲染」逐位一致；
        - 不保证与旧版单次整曲 `infer` 逐位一致（整句 Attention 上下文范围不同），
          两种模式必须显式区分，不能宣称等价/无损。
        - 当前仅支持 batch=1、标量 controls/tension（或 [B,5] 每样本张量）且关闭 48k 旁路。
        """
        flags = {n: m.training for n, m in self.named_modules()}
        try:
            return self._infer_phrased_impl(
                phn_id, phn_dur, note_pitch, ref_mel, seed=seed, tension=tension,
                controls=controls, strict_pitch=strict_pitch, use_pred_dur=use_pred_dur,
                f0_mode=f0_mode, cache=cache, compiled_singer=compiled_singer,
                phrase_min_pause_sec=phrase_min_pause_sec, phrase_breaks=phrase_breaks,
                return_info=return_info, ref_spk_raw=ref_spk_raw)
        finally:
            self._restore_training_flags(flags)

    def _infer_phrased_impl(self, phn_id, phn_dur, note_pitch, ref_mel=None, seed=None,
                            tension=None, controls=None, strict_pitch=False,
                            use_pred_dur=False, f0_mode=None, cache=None,
                            compiled_singer=None, phrase_min_pause_sec=0.25,
                            phrase_breaks=None, return_info=False, ref_spk_raw=None):
        import zlib
        from svs.utils.vae_stats import assert_vae_stats
        from .render_plan import split_phrase_spans

        assert_vae_stats(self.cfg, context="SVSSystem.infer_phrased")
        if self.highfreq is not None:
            raise ValueError("infer_phrased 暂不支持 48k 高频旁路（highfreq.enabled=true）；请用整句 infer")
        if int(phn_id.shape[0]) != 1:
            raise ValueError("infer_phrased 当前仅支持 batch=1")

        def _canon_controls(c):
            if c is None:
                return ()
            if isinstance(c, dict):
                items = []
                for k in sorted(c):
                    v = c[k]
                    if v is None:
                        continue
                    if torch.is_tensor(v):
                        if v.numel() != 1:
                            raise ValueError(
                                f"infer_phrased 暂不支持逐帧 controls[{k}]；请用整句 infer")
                        v = float(v.detach().item())
                    else:
                        v = float(v)
                    if v != 0.0:
                        items.append((str(k), round(v, 12)))
                return tuple(items)
            if torch.is_tensor(c):
                if c.dim() >= 3:
                    raise ValueError("infer_phrased 暂不支持逐帧 controls 张量；请用整句 infer")
                if bool(torch.all(c == 0)):
                    return ()
                return ("tensor", c.detach().clone())
            raise ValueError("controls 须为 None、dict 或 [B,5] 张量")

        if torch.is_tensor(tension):
            if tension.numel() != 1:
                raise ValueError("infer_phrased 暂不支持逐帧 tension；请用整句 infer")
            canon_t = float(tension.detach().item())
        else:
            canon_t = 0.0 if tension is None else float(tension)
        canon_controls = _canon_controls(controls)

        self.eval()
        cache_owner = None
        if cache is not None:
            cache_owner = self._cache_signature()
            if hasattr(cache, "bind"):
                cache.bind(cache_owner)
        if compiled_singer is None:
            singer_key = (tensor_key("singer", cache_owner, ref_mel, ref_spk_raw)
                          if cache is not None else None)
            if cache is not None:
                compiled_singer = cache.get_singer(singer_key)
            if compiled_singer is None:
                spk_emb = self.speaker_embedding(ref_mel=ref_mel, ref_spk_raw=ref_spk_raw)
                compiled_singer = (self.decoder.compile_singer(spk_emb)
                                   if hasattr(self.decoder, "compile_singer")
                                   else {"spk_emb": spk_emb})
                if cache is not None:
                    cache.put_singer(singer_key, compiled_singer)
        spans = split_phrase_spans(
            phn_id[0], phn_dur[0],
            frame_rate=float(getattr(self.cfg.model, "high_rate", 200)),
            min_pause_sec=phrase_min_pause_sec, user_breaks=phrase_breaks)
        if not spans:
            raise ValueError("infer_phrased: 无有效音素/时长全零")
        base_seed = 0 if seed is None else int(seed)
        wavs, acs, infos = [], [], []
        hits = misses = 0
        abs_frame = 0
        for k, (s_i, e_i) in enumerate(spans):
            phn_i = phn_id[:, s_i:e_i]
            dur_i = phn_dur[:, s_i:e_i]
            pitch_i = note_pitch[:, s_i:e_i]
            # 噪声种子：仅由短语内容 + 全局 seed 决定（与缓存/绝对帧位置/控制无关）；
            # 这样中性控制恒等、纯 gain 精确比例、编辑前句不改变后句噪声。
            seed_key = tensor_key("phrase_seed", phn_i, dur_i, pitch_i, base_seed)
            pkey = None
            if cache is not None:
                pkey = tensor_key(
                    "phrase", cache_owner, ref_mel, ref_spk_raw, seed_key, canon_controls, canon_t,
                    bool(strict_pitch), str(f0_mode or ""), bool(use_pred_dur),
                    int(round(phrase_min_pause_sec * 1000)))
            cached = cache.get_phrase(pkey) if cache is not None else None
            if cached is not None:
                wav_i, ac_i = cached
                hits += 1
            else:
                misses += 1
                phrase_seed = zlib.crc32(seed_key.encode()) & 0x7fffffff
                wav_i, ac_i = self._infer_impl(
                    phn_i, dur_i, pitch_i, ref_mel, f0=None, voicing=None,
                    src_48k=None, src_sample_rate=None, seed=phrase_seed,
                    tension=tension, controls=controls,
                    strict_pitch=strict_pitch, use_pred_dur=use_pred_dur,
                    f0_mode=f0_mode, cache=cache, compiled_singer=compiled_singer,
                    ref_spk_raw=ref_spk_raw)
                if cache is not None:
                    cache.put_phrase(pkey, (wav_i, ac_i))
            wavs.append(wav_i)
            acs.append(ac_i)
            n_frames = int(ac_i.shape[-1])
            infos.append({"index": k, "phone_start": int(s_i), "phone_end": int(e_i),
                          "abs_frame": int(abs_frame), "frames": n_frames})
            abs_frame += n_frames
        if len(wavs) > 1:
            wav = torch.cat(wavs, dim=-1)
            acoustic = torch.cat(acs, dim=-1)
        else:
            wav = wavs[0].clone()
            acoustic = acs[0].clone()
        if return_info:
            return wav, acoustic, {
                "render_mode": "phrase_deterministic",
                "n_phrases": len(spans),
                "phrases": infos,
                "phrase_cache_hits": hits,
                "phrase_cache_misses": misses,
            }
        return wav, acoustic

    def infer_200(self, phn_id, dur_frames200, note_pitch, ref_mel=None, seed=None, tension=None,
                  controls=None, strict_pitch=False, use_pred_dur=False, ref_spk_raw=None):
        """批4b 部署入口：200Hz 细粒度时长（5ms/帧）-> 波形。

        全量200Hz 后 infer 内部已统一走 200Hz，本入口仅保留命名兼容，
        直接委托 infer（lyric-only，不使用音频入口/边界头）。
        其余（VAE 硬失败、seed 确定性、48k 旁路）与 infer 完全一致。
        """
        return self.infer(phn_id, dur_frames200, note_pitch, ref_mel, seed=seed,
                          tension=tension, controls=controls, strict_pitch=strict_pitch,
                          use_pred_dur=use_pred_dur, ref_spk_raw=ref_spk_raw)

    def deploy_modules(self):
        """列出真正上线的模块，供文档/审计核对（按路线跳过不存在的编码器/桥接）。"""
        mods = [self.score_encoder, self.lyric_entry, self.decoder, self.vocoder]
        for mod in (self.spk_encoder, self.identity_bridge, self.domain_adapter):
            if mod is not None:
                mods.append(mod)
        if self.highfreq is not None:
            mods.append(self.highfreq)
        return mods
