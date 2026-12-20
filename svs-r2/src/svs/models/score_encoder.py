"""乐谱编码：4 层 Transformer（宽 192-256）+ 音素/时长 -> 帧级内容。

设计要点：
- 乐谱以「音素序列 + 每个音素时长(200Hz 帧，5ms 格点) + 音高(MIDI)」表达；
  npz 落盘时长为 ms（dur_unit="ms"），读取端按 mel_frame_rate 转 200Hz 帧（旧 50Hz 路径仅 legacy）。
- 训练时默认使用真值时长；Step3 可切换到预测时长（作为辅助回归 + 受控替换）。
- 同时输出预测 F0 / 清浊 / 时长，供 Step3 用预测条件逐步替代真值条件。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import TransformerEncoderLayer, f0_to_semitone
from .timing import (FRAME_TIMING_FEATURE_DIM, expand_200hz, expand_hard_200hz,
                     extract_event_features, frame_timing_features,
                     boundary_target_200)
from svs.data.phone_vocab import padding_mask, valid_mask as valid_phone_mask

# 专家建议 2026-12-16：F0 残差权限分三档（单位 cents）。
# Strict 严格等于谱面；Assisted 默认 ±25 cents；Natural ±50 cents。
F0_MODE_CENTS = {"strict": 0.0, "assisted": 25.0, "natural": 50.0}


def cents_to_log_scale(cents: float) -> float:
    """f = base * exp(delta) 中 delta 幅度与 cents 的换算：cents = 1200/ln2 * delta。"""
    return float(cents) * math.log(2.0) / 1200.0


def limit_f0_residual(f0, pitch_frames, max_cents: float):
    """把 f0 相对谱面音高的偏移钳制在 ±max_cents（Strict 时直接返回谱面 Hz）。"""
    base = torch.where(pitch_frames > 0,
                       440.0 * 2.0 ** ((pitch_frames - 69.0) / 12.0),
                       torch.zeros_like(pitch_frames))
    if max_cents is None:
        return f0, base
    if float(max_cents) <= 0.0:
        return base, base
    s = cents_to_log_scale(max_cents)
    ratio = (f0 / base.clamp_min(1e-6)).clamp(math.exp(-s), math.exp(s))
    out = torch.where(pitch_frames > 0, base * ratio, torch.zeros_like(f0))
    return out, base


class ScoreEncoder(nn.Module):
    def __init__(self, cfg, n_phonemes: int):
        super().__init__()
        m = cfg.model
        d = m.d_model
        self.phn_emb = nn.Embedding(n_phonemes, d, padding_idx=0)
        self.pitch_proj = nn.Linear(1, d)
        # 第四轮架构定型：局部双向 Attention + 相对位置；默认不使用全曲绝对音素序号。
        self.attention_type = str(getattr(m, "attention_type", "full")).lower()
        self.use_abs_pos_emb = bool(getattr(
            m, "use_abs_pos_emb", self.attention_type != "local_bidirectional"))
        self.pos_emb = nn.Parameter(torch.randn(1, 4096, d) * 0.02)
        self.pos_emb.requires_grad_(self.use_abs_pos_emb)
        lr_cfg = getattr(m, "local_radius", [6, 8, 8, 10])
        is_local = self.attention_type in ("local", "local_bidirectional", "local_bidir")
        # 第五轮专家建议 P0-3：3 层不应有 4 个半径。局部注意力模式下若为列表，
        # 长度必须精确等于 score_layers；标量视为所有层共用（兼容旧配置）。
        if is_local and isinstance(lr_cfg, (list, tuple)) and len(lr_cfg) != int(m.score_layers):
            raise ValueError(
                f"[ScoreEncoder] local_radius 长度={len(lr_cfg)} != score_layers={int(m.score_layers)}"
                f"（{list(lr_cfg)}）；第五轮要求精确一致，请改配置（15h 方案A [6,8,8]）")
        if isinstance(lr_cfg, (int, float)):
            radii = [int(lr_cfg)] * int(m.score_layers)
        else:
            radii = [int(x) for x in lr_cfg]
            while len(radii) < int(m.score_layers):
                radii.append(radii[-1])
        self.local_radii = radii[:int(m.score_layers)]
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                d, m.score_heads, m.score_ffn, m.score_dropout,
                local_radius=(self.local_radii[i] if is_local else None),
                use_rel_pos=is_local)
            for i in range(int(m.score_layers))
        ])
        self.norm = nn.LayerNorm(d)
        self.ds_factor = m.ds_factor
        self.dur_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        # 审查 P0-2：dur_head 旧初始化 softplus(0)+1≈1.69 帧，而 200Hz 真值均值≈102 帧，
        # 初始 MSE≈10^4，加权后是 mel 损失的数百倍，梯度 126×，mel 不降反升。
        # 把最后一层 bias 初始化到「典型音素时长」，使初始预测落在实际帧数量级，
        # 配合 auxiliary_losses 的 log 空间 MSE，解除损失主导（仍保留学音素间差异的梯度）。
        init_frames = float(getattr(m, "dur_init_frames", 25)) * self.ds_factor
        nn.init.zeros_(self.dur_head[-1].weight)   # 零位恒等：输出只由 bias 决定
        # dur_pred = softplus(bias)+1；要让初始预测≈init_frames，bias 取线性值
        # init_frames-1（softplus(log(x))=log(1+x)≠x，勿用 log）。
        self.dur_head[-1].bias.data.fill_(max(2.0, init_frames - 1.0))
        self.f0_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        self.voicing_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        # 边界标签窗口：config 语义为 50Hz 帧（默认 ±1 帧 = ±20ms），
        # 200Hz 标签须 ×ds_factor（±4 帧），与 01_extract_features / timing 一致。
        self.boundary_radius = int(getattr(m, "boundary_radius", 1))
        # 严格模式 F0 表达幅度：f0_pred = base_hz * exp(tanh(head)*f0_expr_scale)。
        # 专家建议 2026-12-16：优先按 f0_mode 三档（strict=0 / assisted=±25c /
        # natural=±50c）解析；无 f0_mode 的旧配置继续读 f0_expr_scale 保持兼容。
        self.f0_mode = getattr(m, "f0_mode", None)
        if self.f0_mode in F0_MODE_CENTS:
            self.f0_expr_scale = cents_to_log_scale(F0_MODE_CENTS[self.f0_mode])
        else:
            self.f0_expr_scale = float(getattr(m, "f0_expr_scale", 0.12))

        # ---- 专家建议 2026-12-16：帧条件（硬身份 + 前后音素 + 音素内位置 + 事件 + 时间基）----
        # 零初始化末层：初始行为与原 soft content 完全一致，训练时学习硬身份/瞬态修正。
        self.use_frame_condition = bool(getattr(m, "use_frame_condition", True))
        if self.use_frame_condition:
            # 帧条件标量维数：17 标量 + ART_NUM_CLASSES 维 one-hot 发音类别（24）
            n_scalar = int(FRAME_TIMING_FEATURE_DIM)
            in_dim = 3 * d + n_scalar
            # fork_rng：新模块不消耗全局 RNG，保持既有模块初始化序列不变（回归门逐位稳定）
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(1234 + int(d))
                self.frame_cond = nn.Sequential(
                    nn.Linear(in_dim, d), nn.SiLU(), nn.Linear(d, d),
                )
            nn.init.zeros_(self.frame_cond[-1].weight)
            nn.init.zeros_(self.frame_cond[-1].bias)
        else:
            self.frame_cond = None

    def _frame_condition_bias_from_info(self, info):
        """由已算好的 frame_timing_features 结果生成逐帧加性偏置 [B,T,d]（无效帧为 0）。"""
        if self.frame_cond is None:
            return None
        e_cur = self.phn_emb(info["owner_ids"])
        e_prev = self.phn_emb(info["prev_ids"])
        e_next = self.phn_emb(info["next_ids"])
        x = torch.cat([e_cur, e_prev, e_next, info["feats"]], dim=-1)
        return self.frame_cond(x) * info["frame_valid"].to(x.dtype).unsqueeze(-1)

    def _frame_condition_bias(self, phn_id, dur, target_frames, valid_phn):
        """逐帧硬身份/位置/事件/时间基 -> 加性偏置 [B,T,d]（无效帧为 0）。"""
        if self.frame_cond is None:
            return None
        info = frame_timing_features(phn_id, dur, target_frames=target_frames,
                                     valid_mask=valid_phn)
        return self._frame_condition_bias_from_info(info)

    def encode_notes(self, phn_id, phn_dur, note_pitch):
        # phn_id [B,L], phn_dur [B,L], note_pitch [B,L] (MIDI, 0=rest)
        B, L = phn_id.shape
        h = self.phn_emb(phn_id) + self.pitch_proj(note_pitch.float().unsqueeze(-1))
        if self.use_abs_pos_emb:
            h = h + self.pos_emb[:, :L, :]
        pad = padding_mask(phn_id, phn_dur)
        mask = pad  # True = padding
        for layer in self.layers:
            h = layer(h, key_padding_mask=mask)
        h = self.norm(h)
        dur_pred = F.softplus(self.dur_head(h).squeeze(-1)) + 1.0
        return h, dur_pred

    @staticmethod
    def _expand(h, durations, target_frames=None, valid_mask=None):
        # h [B,L,C], durations [B,L] float -> [B,T,C]
        # valid_mask [B,L] bool：True=真实音素。padding 音素先置 0 时长，
        # 否则 clamp_min(1) 会给每个 padding 音素造出一帧杂散帧，污染帧级条件。
        outs = []
        for i in range(h.shape[0]):
            d = durations[i]
            if valid_mask is not None:
                d = torch.where(valid_mask[i], d.clamp_min(1.0), torch.zeros_like(d))
            else:
                d = d.clamp_min(1.0)
            reps = h[i].repeat_interleave(d.round().long(), dim=0)
            outs.append(reps)
        # 按 batch 内最大长度补齐
        T = max(o.shape[0] for o in outs)
        if target_frames is not None:
            T = target_frames
        frame = torch.zeros(h.shape[0], T, h.shape[-1], device=h.device, dtype=h.dtype)
        for i, o in enumerate(outs):
            n = min(o.shape[0], T)
            frame[i, :n] = o[:n]
        return frame

    def forward(self, phn_id, phn_dur, note_pitch, target_frames=None, use_pred_dur=False):
        h, dur_pred = self.encode_notes(phn_id, phn_dur, note_pitch)
        chosen_dur = dur_pred if use_pred_dur else phn_dur.float()
        valid_phn = valid_phone_mask(phn_id, phn_dur)
        frame_h = self._expand(h, chosen_dur, target_frames, valid_mask=valid_phn)
        # legacy 50Hz forward 不再加 200Hz 帧条件（时长单位/帧率不同，避免静默错位）；
        # 主链 forward_200 才启用硬身份/位置/时间基条件。
        pitch_frames = self._expand(note_pitch.float().unsqueeze(-1), chosen_dur,
                                    target_frames, valid_mask=valid_phn).squeeze(-1)

        # 预测 F0：以乐谱音高为基频骨架，网络预测小幅对数偏移
        base_hz = torch.where(pitch_frames > 0, 440.0 * 2.0 ** ((pitch_frames - 69.0) / 12.0), 0.0)
        delta = torch.tanh(self.f0_head(frame_h).squeeze(-1)) * self.f0_expr_scale
        f0_pred = base_hz * torch.exp(delta)
        voiced_gt = (pitch_frames > 0).float()
        # 未经 gate 的清浊 logits 必须暴露出来：voicing_pred 乘了 voiced_gt，
        # 在 rest 帧恒为 0，若拿它反推 logits 会 clamp 触底、梯度恒为 0。
        voicing_logits = self.voicing_head(frame_h).squeeze(-1)  # [B, T50]
        voicing_pred = torch.sigmoid(voicing_logits) * voiced_gt
        return {
            "frame_hidden": frame_h,            # [B, T50, d_model]
            "dur_pred": dur_pred,               # [B, L] 帧数
            "f0_pred": f0_pred,                 # [B, T50] Hz（兼容旧键）
            # 二次评审 P0-2：F0 单位契约显式化——指标/外部调用必须读 *_hz，
            # 禁止再靠"f0_pred 到底是 Hz 还是 semitone"的隐式约定猜测。
            "f0_pred_hz": f0_pred,              # [B, T50] Hz（权威字段）
            "f0_residual_log": delta,           # [B, T50] log 域偏移（tanh*scale）
            "voicing_pred": voicing_pred,       # [B, T50] 推理用（已 gate）
            "voicing_logits": voicing_logits,   # [B, T50] 训练监督用（未 gate）
            "pitch_frames": pitch_frames,       # [B, T50] MIDI
        }

    def forward_200(self, phn_id, dur_frames200, note_pitch, target_frames=None,
                    use_pred_dur=False, boundary_dur=None):
        """批4b：200Hz 高分辨率时序前向。

        dur_frames200: [B,L] 每个音素的 200Hz 帧数（5ms/帧）。边界可落在任意
        5ms 格点，−30ms=−6 帧精确可控（旧 50Hz 的 round 会抹成 −20ms）。
        返回全部 200Hz 帧级张量；content 主干在 200Hz，low_feat 上移由 decoder 处理。
        """
        # 音素级编码：encode_notes 的 padding 判断与时长单位无关（只看 >0）
        h, dur_pred = self.encode_notes(phn_id, dur_frames200, note_pitch)
        # dur_head 在 200Hz 预测帧数（softplus+1）；真值模式下用外部 200Hz 时长
        chosen = dur_pred if use_pred_dur else dur_frames200.float()
        valid_phn = valid_phone_mask(phn_id, dur_frames200)
        frame_h = expand_200hz(h, chosen, target_frames, valid_mask=valid_phn)
        # 专家建议 2026-12-16：硬身份/前后音素/音素内位置/事件/时间基条件。
        event_feats = None
        if self.frame_cond is not None:
            info = frame_timing_features(phn_id, chosen, target_frames=frame_h.shape[1],
                                         valid_mask=valid_phn)
            bias = self._frame_condition_bias_from_info(info)
            if bias is not None and bias.shape[1] == frame_h.shape[1]:
                frame_h = frame_h + bias
            # 显式事件列（is_start/is_end/is_short/min_dist，F0-free）供 Mel Refiner 门使用。
            event_feats = extract_event_features(info["feats"])
        # 音高必须硬时间索引，禁止覆盖率混合（否则 rest(0)→note 产生错误中间音）。
        pitch_frames = expand_hard_200hz(
            note_pitch.float().unsqueeze(-1), chosen, target_frames,
            valid_mask=valid_phn).squeeze(-1)
        base_hz = torch.where(pitch_frames > 0,
                              440.0 * 2.0 ** ((pitch_frames - 69.0) / 12.0), 0.0)
        delta = torch.tanh(self.f0_head(frame_h).squeeze(-1)) * self.f0_expr_scale
        f0_pred = base_hz * torch.exp(delta)
        voiced_gt = (pitch_frames > 0).float()
        voicing_logits = self.voicing_head(frame_h).squeeze(-1)
        voicing_pred = torch.sigmoid(voicing_logits) * voiced_gt
        if target_frames is None:
            target_frames = frame_h.shape[1]
        # 口径统一：config 的 boundary_radius 是 50Hz 帧单位，200Hz 须 ×ds_factor。
        # 审查 P1-2（报告二）：边界标签恒用【真值时长】构造，不跟预测 onset 走——
        # 否则 use_pred_dur=True 的步里边界头被监督去拟合模型自己的展开，与声学事实
        # 脱钩。boundary_dur 缺省时退回 chosen（保持 02/03/推理等其它调用兼容）。
        bnd_dur = boundary_dur if boundary_dur is not None else chosen
        # 第七轮审查 Q2（P0）：把有效音素掩码传入，排除右补零 padding 的句末伪边界。
        # valid_phn 与 expand_200hz 同口径（phn_id!=0 或 真值时长>0）。
        boundary = boundary_target_200(
            bnd_dur, target_frames, radius=self.boundary_radius * self.ds_factor,
            valid_mask=valid_phn)
        return {
            "frame_hidden": frame_h,          # [B, T200, d_model]
            "dur_pred": dur_pred,             # [B, L] 200Hz 帧
            "f0_pred": f0_pred,               # [B, T200] Hz（兼容旧键）
            "f0_pred_hz": f0_pred,            # [B, T200] Hz（权威字段，指标专用）
            "f0_residual_log": delta,         # [B, T200] log 域偏移
            "voicing_pred": voicing_pred,     # [B, T200]
            "voicing_logits": voicing_logits, # [B, T200]
            "pitch_frames": pitch_frames,     # [B, T200]
            "boundary": boundary,             # [B, T200] 200Hz 边界标签
            "event_feats": event_feats,       # [B, T200, 4] 显式事件列（F0-free）
        }

    def auxiliary_losses(
        self, dur_pred, phn_dur, f0_pred, voicing_pred, f0_gt, voicing_gt,
        voicing_logits=None, phn_id=None, valid_len=None,
    ):
        """时长/F0/清浊辅助监督（真值来自精标或对齐工具）。

        voicing_logits：未经 voiced_gt gate 的 logits；提供时直接做 BCEWithLogits，
        使清音帧同样得到梯度。缺省时退回旧的 logit(sigmoid) 往返行为以兼容旧调用。
        phn_id：非 0 才是有效音素；提供时 dur_loss 只在有效位置计算，
        缺省时退回全量 MSE 以兼容旧调用。
        valid_len：帧级有效长度 [B]（200Hz）。提供时 voicing BCE 只算有效帧——
        审查 P2（第五轮）：padding 帧 voicing_gt=0 会把 logits 推向 0，稀释有效
        清浊梯度（实测全帧 1.127 vs 掩码 0.127）。不传则保持旧行为。

        审查 P0-2：时长监督在 **log 帧数空间**计算。此前用原始 200Hz 帧数 MSE，
        真值 48–176 帧（均值≈102）、dur_head 初始输出≈1.69 帧 → 初始 MSE≈10^4，
        加权后占训练损失 96.9–99.0%、梯度是 mel 的 126×，mel 不降反升。
        log 空间把「相对时长误差」归一到 O(1)，与 mel 同量级，仍保留音素间差异的梯度。
        """
        gt_dur = phn_dur.float()
        if phn_id is None:
            dur_loss = F.mse_loss(torch.log(dur_pred.clamp_min(1.0)),
                                  torch.log(gt_dur.clamp_min(1.0)))
        else:
            # 第七轮审查 Q7（P1）：与 forward_200 的展开谓词统一为 phone_vocab.valid_mask
            # （phn_id!=PAD 或 真值时长>0；新词表 pau 用独立 ID，旧数据 0+dur>0 仍兼容）。
            valid = valid_phone_mask(phn_id, gt_dur)
            if bool(valid.any()):
                dur_loss = F.mse_loss(torch.log(dur_pred[valid].clamp_min(1.0)),
                                      torch.log(gt_dur[valid].clamp_min(1.0)))
            else:
                # 全 padding 时空集的 MSE 是 NaN；返回保留计算图的零张量。
                dur_loss = dur_pred.sum() * 0.0
        # 半音域用 /12 归一到「八度」量纲，避免早期 F0 损失数量级压过 mel。
        # 注：f0_to_semitone 的 ref 参数已真实生效（审查 P2-8）：ref=440 时等价于
        # 69+12*log2(f/440)；此处不传即用默认 A4=440 基准。
        # 审查 P0-3：只在 GT 有声帧监督 F0。f0_to_semitone(0)=0，而 f0_pred 只要
        # 谱面有 note 就非零；辅音/气口/起音帧 pyworld 判无声但对齐仍给 note pitch，
        # 全帧 MSE 会产生 5 八度量级的不可约损失，把 delta 推向 -0.12 饱和（系统性
        # 偏低 ~2 半音）并经共享 frame_h 污染 mel 重建条件。清浊交给 voicing_loss。
        voiced = f0_gt > 0
        if valid_len is not None:
            # 2026-12-17：padding 区若有非零 f0（旧/异常 npz 残值）不得进入 F0 监督；
            # 正常 collate 零填充时结果与旧实现逐位一致。
            _pos = torch.arange(f0_gt.shape[-1], device=f0_gt.device).unsqueeze(0)
            _vm = _pos < valid_len.reshape(-1, 1).to(f0_gt.device)
            voiced = voiced & _vm
        if bool(voiced.any()):
            f0_loss = F.mse_loss(
                (f0_to_semitone(f0_pred) / 12.0)[voiced],
                (f0_to_semitone(f0_gt) / 12.0)[voiced],
            )
        else:
            # 全无声批次：返回保留计算图的零张量（与 dur_loss 的空集处理一致）。
            f0_loss = f0_pred.sum() * 0.0
        if voicing_logits is None:
            voicing_logits = torch.logit(voicing_pred.clamp(1e-4, 1 - 1e-4))
        if valid_len is None:
            voicing_loss = F.binary_cross_entropy_with_logits(voicing_logits, voicing_gt)
        else:
            T = voicing_logits.shape[-1]
            pos = torch.arange(T, device=voicing_logits.device).unsqueeze(0)
            vl = valid_len.reshape(-1, 1).to(voicing_logits.device)
            vmask = (pos < vl).to(voicing_logits.dtype)
            voicing_loss = (F.binary_cross_entropy_with_logits(
                voicing_logits, voicing_gt, reduction="none") * vmask).sum() / (vmask.sum() + 1e-8)
        return {"dur": dur_loss, "f0": f0_loss, "voicing": voicing_loss}
