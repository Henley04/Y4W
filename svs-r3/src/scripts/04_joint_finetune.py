#!/usr/bin/env python3
"""Step 3：联合微调。解冻解码器；混入"仅乐谱条件"批次；逐步用预测时长/F0 替代真值。

术语澄清（审查 P1-6）："仅乐谱批次"指**模型输入**只有乐谱条件——用预测 F0/时长
替代真值、跳过音频入口 GRL 分支，不喂任何音频内容特征；但**监督目标**仍是配对
音频的 80 维 log-mel(dB)（没有目标就无法计算重建损失）。因此"仅乐谱验证损失"=
给定纯乐谱条件时重建目标 mel 的误差，衡量"脱离音频输入后乐谱条件是否足够"，
而非"没有音频目标"。音频入口重建分数不作为成功标准。

2026-12-19（docs/answer-20261219.md）实验 0：
- 条件由 `svs.train.curriculum.sample_condition` 按**绝对步数连续概率**抽样，
  不再用 `step >= total // 4` 硬阈值（早停时课程根本没启动）；
- 验证四种条件组合（GT/pred dur × GT/pred F0），主条件由 `eval_primary_condition`
  指定，早停/best 与之绑定；
- 损失拆分记录 `mel_l1/delta1/delta2/short/boundary/f0/voicing/duration/total`
  以及各自的 raw/weighted，train 与 val 同口径；
- 边界/F0/清浊/时长指标的 dB 域验证由 `svs.train.metrics.compute_validation_metrics`
  计算，分组（source/singer/ref 是否回退）在 collate 的 batch 字段上完成；
- 启动即打印参数冻结/LoRA/reinit 审计与 ref_mel 回退审计并落盘 JSON。

部署 duration 语义（勿混淆）：`SVSSystem.infer(..., use_pred_dur=False)` 默认使用
**外部给定的 phn_dur**（准确时长，08_infer 不传 `--use-pred-dur` 即此路径），
所以 `eval_use_pred_dur=false` 的主验证口径成立；`--use-pred-dur` 才切到时长模型
dur_head 的预测值（另有规则/其它模型提供时同理）。四条件验证把两种来源都覆盖。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from torch.optim import AdamW

from scripts_common import (
    add_common_args, build, default_out, params_of, set_requires_grad,
    build_acoustic_train_extras, assert_trainable_matches_optimizer,
    freeze_for_acoustic_training, configure_spk_encoder, freeze_legacy_unused,
)
from svs.data.phone_vocab import valid_mask as valid_phone_mask
from svs.models.adversarial import entry_adv_loss
from svs.models.timing import boundary_target_200, warp_index_pred_to_gt
from svs.train.losses import (
    frame_mask, acoustic_reconstruction, mel_delta_loss, mel_delta_delta_loss,
    short_time_loss, boundary_bce_loss, resolve_aux_lambdas, resolve_mel_loss_weights,
)
from svs.train.curriculum import EVAL_CONDITIONS, curriculum_probs, sample_condition
from svs.train.metrics import (
    compute_validation_metrics, denormalize_acoustic, resolve_acoustic_stats,
)
from svs.train.trainer import Trainer
from svs.train.audit import (
    audit_parameters, print_param_audit, save_param_audit,
    audit_ref_fallback, print_ref_fallback_audit, save_ref_fallback_audit,
)


def _batch_groups(batch):
    """把 collate 产出的分组字段转成 metrics.compute_validation_metrics 的 groups。"""
    groups = []
    for key, prefix in (("source_ids", "by_source"), ("singer_ids", "by_singer")):
        ids, labels = batch.get(key), batch.get(key.replace("_ids", "_labels"))
        if torch.is_tensor(ids):
            groups.append({"prefix": prefix, "ids": ids, "labels": labels or {}})
    ref = batch.get("reference_is_target")
    if torch.is_tensor(ref):
        ids = ref.reshape(-1).long()
        groups.append({"prefix": "by_ref", "ids": ids,
                       "labels": {0: "external", 1: "fallback"}})
    return groups


def make_step_fn():
    def step_fn(model, batch, cfg, step):
        spk = model.speaker_embedding(batch=batch)
        # 连续概率课程 + 确定性抽样；验证期 _force_* 覆盖优先（见 curriculum）。
        cond = sample_condition(cfg, step)
        probs = cond["probs"]
        use_pred_f0 = bool(cond["use_pred_f0"])
        use_pred_dur = bool(cond["use_pred_dur"])
        score_only = bool(cond["score_only"])
        # 全量200Hz：score_encoder 只前向一次（forward_200），输出既喂解码条件、
        # 又参与 aux 监督；单次编码保证「解码用 f0」与「aux 的 f0_pred」同源。
        # 注意：这里不再用 `score_only or use_pred_f0`——四条件验证中的
        # gt_dur_gt_f0 明明 _force_score_only=True（跳过音频入口），但必须真用 GT F0。
        score = model.score_encoder.forward_200(
            batch["phn_id"], batch["phn_dur"], batch["note_pitch"],
            target_frames=batch["acoustic"].shape[-1], use_pred_dur=use_pred_dur,
            # P1-2：边界标签恒用真值时长，预测时长步不让标签跟预测 onset 漂移。
            # （warp 对齐下边界标签改由本 step_fn 在预测栅格重建，见下。）
            boundary_dur=batch["phn_dur"],
        )
        # ---- r3 双展开修复（warp 对齐；outputs/ablation_r3/REPORT.md §6）----
        # 预测时长批次把 GT 目标（mel/F0/voicing）按音素内比例重采样到预测栅格、
        # 边界标签在预测栅格重建、解码器帧掩码取预测栅格有效前缀——监督与帧栅格
        # 严格同栅格，杜绝尖锐信号（boundary 尖峰/voicing 阶跃）的逐帧错位监督。
        # 默认 legacy 完全 no-op（与 r2/r3 行为逐位一致）；与 mask 消融开关
        # ablation_mask_bnd_voicing_on_pred_dur 正交可叠加。
        pred_align = str(getattr(cfg.train, "pred_dur_alignment", "legacy")).lower()
        # 评估模式保持 legacy：四条件 eval 的标签/目标构造与 A–F 完全可比；
        # warp 只作用于训练步的监督对齐。
        warp_on = bool(use_pred_dur and pred_align == "warp"
                       and not getattr(cfg.train, "_eval_mode", False))
        T_ac = batch["acoustic"].shape[-1]
        vl = batch.get("valid_len")
        dur_pred_det = score["dur_pred"].detach()
        if warp_on:
            vm = valid_phone_mask(batch["phn_id"], batch["phn_dur"])
            widx, wvalid = warp_index_pred_to_gt(dur_pred_det, batch["phn_dur"],
                                                 T_ac, valid_mask=vm)
            # 索引必须展开到完整 [B,80,T]：expand(B,-1,T) 的 -1 保持尺寸 1，
            # gather 会只取 1 个通道（[B,1,T]），short_time_targets 对空通道切片
            # 求均值得 NaN 而 mel L1 因广播恰好有限——r3-warp 调试实锤过的陷阱。
            acoustic_t = torch.gather(
                batch["acoustic"], 2, widx.unsqueeze(1).expand_as(batch["acoustic"]))
            f0_t = torch.gather(batch["f0"], 1, widx)
            vo_t = torch.gather(batch["voicing"], 1, widx)
            vl_w = torch.minimum(vl, wvalid.sum(dim=1).long()) if vl is not None \
                else wvalid.sum(dim=1).long()
            bnd_r = int(model.score_encoder.boundary_radius * model.score_encoder.ds_factor)
            vl_use = vl_w
            warp_grid_ratio = float(
                (dur_pred_det * vm.to(dur_pred_det.dtype)).sum(dim=1)
                .div(vl.to(dur_pred_det.dtype).clamp_min(1.0)).mean())
        else:
            acoustic_t, f0_t, vo_t = batch["acoustic"], batch["f0"], batch["voicing"]
            vl_use = vl
            warp_grid_ratio = 0.0
        if use_pred_f0:
            f0_used, vo_used = score["f0_pred"], score["voicing_pred"]
        else:
            # warp 下解码条件用同栅格 warped GT F0/清浊（部署同构）；legacy 不变。
            f0_used, vo_used = f0_t, vo_t
        ly = model.forward_lyric_200(
            batch["phn_id"], batch["phn_dur"], batch["note_pitch"],
            f0_used, vo_used, spk,
            return_boundary=True, return_unc=bool(cfg.model.use_uncertainty),
            use_pred_dur=use_pred_dur, f0_override=f0_used,
            voicing_override=vo_used, score=score, return_aux=True,
            valid_len=vl_use,
        )
        mask = frame_mask(vl_use, T_ac)
        # ---- 损失消融（A/B/C/D）：生效权重由 resolve_mel_loss_weights 统一决定 ----
        mel_w = resolve_mel_loss_weights(cfg)
        mel_recon, extra = acoustic_reconstruction(
            ly["acoustic"], acoustic_t, cfg=cfg,
            logvar=ly.get("logvar"), lam_unc=cfg.train.lam_unc, mask=mask,
        )
        # 纯 mel L1（旧 43 维路径 bap_dim>0 时 extra["mel_l1"] 只含 mcep 分组；
        # mel_recon 另含 lam_bap*bap，用 mel_recon_raw 单独记录，不混入 mel_l1）。
        mel_l1_raw = float(extra["mel_l1"])
        mel_recon_raw = float(mel_recon.detach())
        d_cfg = getattr(cfg, "data", None)
        vmean = getattr(d_cfg, "vae_mean", 0.0) if d_cfg is not None else 0.0
        vscale = getattr(d_cfg, "vae_scale", 1.0) if d_cfg is not None else 1.0
        C_pred = ly["acoustic"].shape[1]
        if not (isinstance(vmean, (list, tuple)) and len(vmean) == C_pred
                and isinstance(vscale, (list, tuple)) and len(vscale) == C_pred):
            vmean, vscale = 0.0, 1.0
        d1 = (mel_delta_loss(ly["acoustic"], acoustic_t, mask=mask,
                             vmean=vmean, vscale=vscale)
              if mel_w["delta1"] > 0 else mel_recon * 0.0)
        d2 = (mel_delta_delta_loss(ly["acoustic"], acoustic_t, mask=mask,
                                   vmean=vmean, vscale=vscale)
              if mel_w["delta2"] > 0 else mel_recon * 0.0)
        delta1_raw, delta2_raw = float(d1.detach()), float(d2.detach())
        short_raw = 0.0
        mel_total = mel_recon + mel_w["delta1"] * d1 + mel_w["delta2"] * d2
        if mel_w["short"] > 0 and "short_aux" in ly:
            short = short_time_loss(ly["short_aux"], acoustic_t, mask)
            short_raw = float(short.detach())
            mel_total = mel_total + mel_w["short"] * short
        # P0：boundary_logits/target [B,T]，mask [B,1,T] 必须 squeeze(1) 到 [B,T]。
        # P1-5：legacy 用 score 平滑边界标签；warp 对齐（r3 修复）下边界标签在
        # 预测栅格重建——同 boundary_target_200 口径、与预测栅格 logits 同栅格，
        # 杜绝尖锐信号的逐帧错位监督。
        if warp_on:
            bnd_target = boundary_target_200(dur_pred_det, T_ac, radius=bnd_r,
                                             valid_mask=vm)
        else:
            bnd_target = ly["score"]["boundary"]
        bnd_mask = mask.squeeze(1)
        # 第五轮 4.3：边界类别平衡（方案 B：正负分别归一化，支持 hard/soft 标签）。
        # 边界正样本极稀疏，普通 mean 被大量负帧主导；分别归一化后正样本贡献稳定，
        # λ_- 控制负样本权重（<1 抑制负样本主导）。radius=4@200Hz 由 ScoreEncoder 构造标签。
        bnd_neg_w = float(getattr(cfg.train, "boundary_neg_weight", 0.5))
        bnd_use_bal = bool(getattr(cfg.train, "boundary_class_balanced", True))
        bnd, bnd_m = boundary_bce_loss(
            ly["boundary_logits"], bnd_target, mask=bnd_mask,
            class_balanced=bnd_use_bal, neg_weight=bnd_neg_w)
        # λ_f0 拆成 pitch/voicing/duration 三项（默认 0.5/0.5/0.05 与旧式等效）。
        aux_w = resolve_aux_lambdas(cfg)
        aux = model.score_encoder.auxiliary_losses(
            ly["score"]["dur_pred"], batch["phn_dur"],
            ly["score"]["f0_pred"], ly["score"]["voicing_pred"],
            f0_t, vo_t,
            voicing_logits=ly["score"].get("voicing_logits"),
            phn_id=batch["phn_id"], valid_len=vl_use,
        )
        pitch, voicing, duration = aux["f0"], aux["voicing"], aux["dur"]
        pitch_raw, voicing_raw, duration_raw = (float(pitch.detach()),
                                                float(voicing.detach()),
                                                float(duration.detach()))
        lam_bnd = float(getattr(cfg.train, "lam_bnd", 1.0))
        # r3 消融 Q2：预测时长批次的帧栅格与 GT 目标错位，可选 mask 边界/清浊监督。
        mask_bnd_voicing = bool(getattr(
            cfg.train, "ablation_mask_bnd_voicing_on_pred_dur", False))
        if mask_bnd_voicing and use_pred_dur:
            bnd = bnd * 0.0
            voicing = voicing * 0.0
        loss = (mel_total + lam_bnd * bnd
                + aux_w["pitch"] * pitch + aux_w["voicing"] * voicing
                + aux_w["duration"] * duration)
        total_before_adv = float(loss.detach())
        # ---- train/val 同口径分量日志（raw/weighted 成对）----
        vo_gt = vo_t  # warp 下日志与损失同口径（warped 清浊）
        voiced_count = (float(((vo_gt > 0.5).float() * mask.squeeze(1)).sum())
                        if vo_gt is not None else 0.0)
        metrics = {
            "mel_l1": mel_l1_raw, "mel_l1_raw": mel_l1_raw,
            "mel_l1_weighted": mel_l1_raw, "mel_recon_raw": mel_recon_raw,
            "delta1": delta1_raw, "delta1_raw": delta1_raw,
            "delta1_weighted": mel_w["delta1"] * delta1_raw,
            "delta2": delta2_raw, "delta2_raw": delta2_raw,
            "delta2_weighted": mel_w["delta2"] * delta2_raw,
            "short": short_raw, "short_raw": short_raw,
            "short_weighted": mel_w["short"] * short_raw,
            "boundary": float(bnd.detach()), "boundary_raw": float(bnd.detach()),
            "boundary_weighted": lam_bnd * float(bnd.detach()),
            "boundary_raw_elem": float(bnd_m.get("boundary_raw", 0.0)),
            "boundary_pos_loss": float(bnd_m.get("boundary_pos_loss", 0.0)),
            "boundary_neg_loss": float(bnd_m.get("boundary_neg_loss", 0.0)),
            "boundary_positive_ratio": float(bnd_m.get("boundary_pos_ratio", 0.0)),
            "boundary_neg_weight": bnd_neg_w,
            "boundary_balanced_mode": float(bnd_m.get("boundary_balance_mode", 0.0)),
            "ablation_mask_bnd_voicing_on_pred_dur": float(mask_bnd_voicing),
            "ablation_masked_this_step": float(mask_bnd_voicing and use_pred_dur),
            "warp_on": float(warp_on),
            "warp_grid_ratio": warp_grid_ratio,
            "f0": pitch_raw, "f0_raw": pitch_raw,
            "f0_weighted": aux_w["pitch"] * pitch_raw,
            "voicing": voicing_raw, "voicing_raw": voicing_raw,
            "voicing_weighted": aux_w["voicing"] * voicing_raw,
            "duration": duration_raw, "duration_raw": duration_raw,
            "duration_weighted": aux_w["duration"] * duration_raw,
            # 二次评审 P1-7：total 命名语义明确化——所有项均已加权，没有"未加权 total"。
            # total_before_adv 是不含 adv 的最终 weighted total；total_with_adv 含 adv；
            # total_raw/total 保留兼容键（都指向当前最终 total）。
            "total_before_adv": total_before_adv,
            "total_with_adv": total_before_adv,
            "total_weighted": total_before_adv,
            "total_raw": total_before_adv,
            "total": total_before_adv,
            # adv 每步都记录（score_only 步为 0），便于计算 adv exposure ratio。
            "adv_raw": 0.0, "adv_weighted": 0.0, "adv_active": 0.0,
            # 调度概率（期望曝光）与实际采用的布尔标志分开记录。
            "p_gt_dur": probs["p_gt_dur"], "p_pred_dur": probs["p_pred_dur"],
            "p_score_only": probs["p_score_only"], "p_pred_f0": probs["p_pred_f0"],
            "use_gt_dur": float(not use_pred_dur), "use_pred_dur": float(use_pred_dur),
            "use_gt_f0": float(not use_pred_f0), "use_pred_f0": float(use_pred_f0),
            "score_only": float(score_only),
            "valid_frame_count": float(mask.sum()),
            "voiced_frame_count": voiced_count,
            # 旧脚本/旧日志兼容键。
            "acoustic": float(mel_total.detach()),
            "delta_l1": delta1_raw, "delta2_l1": delta2_raw, "short_aux": short_raw,
            "pred_f0" if use_pred_f0 else "gt_f0": float(use_pred_f0),
        }
        metrics["score_only_mel" if score_only else "paired_mel"] = float(mel_total.detach())
        # 二次评审 P1-3：extra（acoustic_reconstruction 别名）不得无条件覆盖新日志字段。
        # setdefault 保留本函数已明确定义的 mel_l1/mel_recon_raw 等口径；仅补缺失别名。
        for k, v in extra.items():
            metrics.setdefault(k, v)
        # 二次评审 P1-5：bap/unc 从 extra 真实提取（acoustic_reconstruction 返回 bap_l1 /
        # unc_spread），不再伪造为 0；无对应项时为 0 并标记 inactive。
        lam_bap = float(getattr(cfg.train, "lam_bap", 5.0))
        bap_raw = float(extra.get("bap_l1", 0.0))
        unc_raw = float(extra.get("unc_raw", extra.get("unc_spread", 0.0)))
        has_unc = bool(getattr(cfg.model, "use_uncertainty", False))
        metrics["bap_raw"] = bap_raw
        metrics["bap_weighted"] = lam_bap * bap_raw
        metrics["bap_active"] = float(bap_raw > 0.0)
        metrics["unc_raw"] = unc_raw
        metrics["unc_weighted"] = unc_raw
        metrics["unc_active"] = float(has_unc)
        if not score_only and bool(getattr(cfg.train, "use_entry_adv", True)):
            # E1-14 方案 A：use_entry_adv=false 时全程不读 ssl_units、不碰 audio_entry/disc。
            # 教师分支 detach：GRL 不应反向推动音频入口。入口 50Hz 上采样到 200Hz 对齐。
            feat_audio = model.audio_entry(batch["ssl_units"]).detach()
            feat_audio = F.interpolate(feat_audio, size=ly["content"].shape[-1], mode="nearest")
            adv = entry_adv_loss(model.disc, feat_audio, ly["content"], cfg.train.grl_alpha,
                                 valid_len=batch["valid_len"])
            lam_adv = float(cfg.train.lam_adv)
            loss = loss + lam_adv * adv
            # 二次评审 P1-7：adv 纳入 raw/weighted 拆分；total 在加入 adv 后重新赋值，
            # 且 total_raw 也更新为含 adv 的最终值（旧代码 total_raw 不含 adv，日志无法重建）。
            adv_raw = float(adv.detach())
            metrics["adv"] = adv_raw
            metrics["adv_raw"] = adv_raw
            metrics["adv_weighted"] = lam_adv * adv_raw
            metrics["adv_active"] = 1.0
            total_with_adv = float(loss.detach())
            metrics["total_with_adv"] = total_with_adv
            metrics["total_weighted"] = total_with_adv
            metrics["total_raw"] = total_with_adv
            metrics["total"] = total_with_adv
        if bool(getattr(cfg.train, "_eval_mode", False)):
            # 二次评审 P0-1：训练在 VAE 归一化域 (x-μ)/σ 计算，dB 指标必须先反归一化。
            # 无 stats 时 resolve_acoustic_stats 返回恒等 (0,1) + ok=False，此时诚实标记
            # acoustic_domain_code=0/db_metrics_valid=0，不得把结果当 dB 门。
            vmean, vscale, stats_ok = resolve_acoustic_stats(cfg, ly["acoustic"].shape[1])
            pred_db = denormalize_acoustic(ly["acoustic"], vmean, vscale)
            target_db = denormalize_acoustic(batch["acoustic"], vmean, vscale)
            # 二次评审 P0-3：正式验证路径禁止隐式回退到旧 f0_pred 键；缺权威 Hz 字段直接失败。
            if "f0_pred_hz" not in score:
                raise RuntimeError(
                    "score output missing authoritative 'f0_pred_hz'; "
                    "refusing to fall back to legacy f0_pred for validation metrics")
            metrics.update(compute_validation_metrics(
                pred_db, target_db, valid_len=batch.get("valid_len"),
                f0_pred=score["f0_pred_hz"], f0_gt=batch["f0"],
                voicing_pred=score["voicing_pred"], voicing_gt=batch["voicing"],
                dur_pred=score["dur_pred"], dur_gt=batch["phn_dur"],
                phn_id=batch["phn_id"],
                boundary_logits=ly.get("boundary_logits"),
                boundary_target=bnd_target,
                frame_rate=float(getattr(cfg.data, "mel_frame_rate", 200.0)),
                ref_fallback=batch.get("reference_is_target"),
                groups=_batch_groups(batch),
                acoustic_domain="db" if stats_ok else "normalized",
                f0_unit="hz",
            ))
        return loss, metrics
    return step_fn


def final_summary(stats):
    """返回 (打印串, best 数值)；无有效指标时打印 N/A，best 与打印同一变量。"""
    key = stats.get("val_metric_key") or stats.get("best_val_metric_key")
    val = stats.get("best_val_metric")
    if val is None and key:
        seq = (stats.get("history") or {}).get(key) or []
        if seq:
            val = sum(float(x) for x in seq) / max(1, len(seq))
    if val is None or not math.isfinite(float(val)):
        print(f"[step3][WARN] 无有效验证指标 {key!r}（history 为空 / ckpt 元数据缺 "
              "best_val_metric）；打印 N/A，不得伪造 0.0000")
        return "N/A", None
    return f"{key}={float(val):.4f}", float(val)


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__), __doc__)
    args = p.parse_args()
    cfg, dataset, loader, model = build(args)
    # E1-14 方案 A：15h lyric-only 路线全程不读 ssl_units、不训 audio_entry/disc。
    use_adv = bool(getattr(cfg.train, "use_entry_adv", True))
    trainable_front = [model.score_encoder, model.lyric_entry, model.decoder]
    if use_adv:
        trainable_front = trainable_front + [model.disc]
    set_requires_grad(trainable_front, True)
    backend_frozen = freeze_for_acoustic_training(model) + freeze_legacy_unused(model)
    set_requires_grad([model.audio_entry], False)
    backend_frozen = backend_frozen + [model.audio_entry]
    if not use_adv:
        set_requires_grad([model.disc], False)
        backend_frozen = backend_frozen + [model.disc]
    # §2 顺序依赖：音色编码器默认冻结；须先 01d 预训练 + --spk-ckpt 加载。
    spk_mode = str(getattr(cfg.train, "spk_mode", "frozen")).lower()
    spk_frozen = configure_spk_encoder(model, cfg, spk_mode)
    backend_frozen = backend_frozen + spk_frozen
    route = str(getattr(model, "speaker_route", "legacy"))
    acoustic_trainable = list(trainable_front)
    base_lr = cfg.train.lr * 0.5
    if route == "pretrained_external":
        # V2 S0：IdentityBridge（7,168 参数）与 decoder 同主参数组（实际 base_lr）；
        # domain_adapter 已由 configure_spk_encoder 冻结；不构造旧 spk_encoder。
        if getattr(model, "identity_bridge", None) is not None:
            acoustic_trainable = acoustic_trainable + [model.identity_bridge]
        print(f"[step3] V2 音色路线: identity_bridge 入主参数组，实际 base_lr={base_lr:.6e}"
              f"（= train.lr×0.5 既有语义；日志/optimizer 同源）")
        opt = AdamW(params_of(*acoustic_trainable), lr=base_lr,
                    weight_decay=cfg.train.weight_decay)
    elif spk_mode == "joint":
        acoustic_trainable = acoustic_trainable + [model.spk_encoder]
        opt = AdamW(params_of(*acoustic_trainable), lr=base_lr,
                    weight_decay=cfg.train.weight_decay)
    elif spk_mode == "low_lr":
        spk_lr = base_lr * float(getattr(cfg.train, "spk_lr_ratio", 0.05))
        opt = AdamW(
            [{"params": params_of(*acoustic_trainable), "lr": base_lr},
             {"params": params_of(model.spk_encoder), "lr": spk_lr}],
            lr=base_lr, weight_decay=cfg.train.weight_decay,
        )
    else:
        opt = AdamW(params_of(*acoustic_trainable), lr=base_lr,
                    weight_decay=cfg.train.weight_decay)
    assert_trainable_matches_optimizer(model, opt, context="step3")
    out = default_out(args, "step3_joint")
    print(f"[step3] 条件课程起点概率={curriculum_probs(cfg, 0)}（绝对步数连续调度）")
    # ---- 实验 0：启动审计（参数冻结/LoRA/reinit + ref_mel 回退）----
    audits = {}
    if bool(getattr(cfg.train, "audit_params", True)):
        audits["params"] = audit_parameters(model, cfg=cfg, optimizer=opt, context="step3")
        print_param_audit(audits["params"])
        save_param_audit(os.path.join(out, "param_audit.json"), audits["params"])
    ref_audit = getattr(dataset, "_ref_fallback_audit", None)
    if ref_audit is not None and bool(getattr(cfg.data, "audit_ref_fallback", True)):
        audits["ref_fallback"] = ref_audit
        save_ref_fallback_audit(os.path.join(out, "ref_fallback_audit.json"), ref_audit)
    step_fn = make_step_fn()
    scheduler, eval_loader, eval_kwargs = build_acoustic_train_extras(cfg, dataset, opt)
    # 四条件验证：cond 覆写 eval_overrides；主条件决定 early-stop/best。
    # 旧单条件路径保留 eval_use_pred_dur / _force_pred_f0 语义以兼容旧配置。
    four = bool(getattr(cfg.train, "eval_four_conditions", True))
    legacy_pred_dur = bool(getattr(cfg.train, "eval_use_pred_dur", True))
    if four and eval_loader is not None:
        eval_conds = EVAL_CONDITIONS
        eval_overrides = {}
        primary = str(getattr(cfg.train, "eval_primary_condition", "gt_dur_pred_f0"))
        if primary not in eval_conds:
            print(f"[step3][WARN] eval_primary_condition={primary!r} 不在四条件中，"
                  f"回退 gt_dur_pred_f0")
            primary = "gt_dur_pred_f0"
        print(f"[step3] 验证四条件={list(eval_conds)}，主条件={primary}"
              "（legacy eval_use_pred_dur 在四条件下由条件覆写）")
    else:
        eval_conds = None
        eval_overrides = {"_force_pred_dur": legacy_pred_dur, "_force_pred_f0": True}
        primary = str(getattr(cfg.train, "eval_primary_condition", "val_loss"))
    trainer = Trainer(cfg, model, opt, out, device=torch.device(args.device),
                      frozen_modules=backend_frozen,
                      scheduler=scheduler, eval_loader=eval_loader,
                      eval_fn=step_fn, eval_score_only=True,
                      eval_overrides=eval_overrides,
                      eval_conditions=eval_conds, eval_primary_condition=primary,
                      **eval_kwargs)
    stats = trainer.run(loader, step_fn, ckpt_name="joint.pt")
    record = {k: v for k, v in stats.items() if k != "history"}
    record["audits"] = audits
    with open(os.path.join(out, "train_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, ensure_ascii=False, default=str)
    # r3 诊断补齐：r2 train_stats 丢弃 history，无法核对训练曲线；单独落盘不膨胀 stats。
    try:
        hist = stats.get("history", {}) or {}
        hist = {str(k): [float(x) for x in list(v)] for k, v in hist.items()}
        with open(os.path.join(out, "train_history.json"), "w", encoding="utf-8") as fh:
            json.dump(hist, fh, ensure_ascii=False)
    except Exception as exc:
        print(f"[step3][WARN] train_history.json 写入失败: {exc}")
    summary, _best = final_summary(stats)
    print(f"[step3] 完成；验证主指标 {summary}（与 best_val_metric 同源），目录={out}")


if __name__ == "__main__":
    main()
