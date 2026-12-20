#!/usr/bin/env python3
"""Step 2：歌词入口桥接。冻结解码器，训歌词入口匹配其期望输入分布。

边界分类头只吃精标边界；可靠音素区间用池化 SSL 表征辅助监督，不逐帧复原气声/混响。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.optim import AdamW

from scripts_common import (
    add_common_args, build, default_out, params_of, set_requires_grad,
    build_acoustic_train_extras, assert_trainable_matches_optimizer,
    freeze_for_acoustic_training, freeze_legacy_unused,
)
from svs.models.adversarial import entry_adv_loss
from svs.train.losses import (frame_mask, acoustic_reconstruction,
                              onset_aware_reconstruction, short_time_loss)
from svs.train.trainer import Trainer, eval_frozen_modules


def make_step_fn():
    def step_fn(model, batch, cfg, step):
        spk = model.speaker_embedding(batch=batch).detach()
        # 教师：音频入口表征（已冻结，50Hz），上采样到 200Hz 与学生 content 对齐。
        feat_audio = model.audio_entry(batch["ssl_units"]).detach()
        feat_audio = F.interpolate(feat_audio, size=batch["acoustic"].shape[-1],
                                   mode="nearest")
        # 全量200Hz：歌词入口 + 200Hz 边界头。
        ly = model.forward_lyric_200(
            batch["phn_id"], batch["phn_dur"], batch["note_pitch"],
            batch["f0"], batch["voicing"], spk, return_boundary=True,
            target_frames=batch["acoustic"].shape[-1], return_aux=True,
            valid_len=batch.get("valid_len"),
        )
        mask = frame_mask(batch["valid_len"], batch["acoustic"].shape[-1])
        if bool(getattr(cfg.train, "use_onset_loss", False)) and "boundary" in batch:
            # 批4a：onset 加权 + mel delta，强化短音符/边界的时序响应。
            mel_loss, extra = onset_aware_reconstruction(
                ly["acoustic"], batch["acoustic"], cfg=cfg,
                boundary=batch["boundary"], mask=mask,
                lam_delta=float(getattr(cfg.train, "lam_delta", 0.1)),
                onset_radius=int(getattr(cfg.train, "onset_radius", 2)),
                onset_boost=float(getattr(cfg.train, "onset_boost", 2.0)),
            )
        else:
            mel_loss, extra = acoustic_reconstruction(ly["acoustic"], batch["acoustic"], cfg=cfg, mask=mask)
        # 专家建议 2026-12-16：短时辅助监督（分带/RMS/谱通量）
        short_val = None
        if "short_aux" in ly and bool(getattr(cfg.train, "use_short_loss", False)):
            short_val = short_time_loss(ly["short_aux"], batch["acoustic"], mask)
            mel_loss = mel_loss + float(getattr(cfg.train, "lam_short", 0.1)) * short_val
            extra = dict(extra); extra["short_aux"] = float(short_val.detach())
        # 全量200Hz：boundary 标签/边界头同为 200Hz，mask 无需 //ds。
        # 审查 P1-5：用 forward_200 现场构造的 5ms 平滑标签（ly["score"]["boundary"]），
        # 而非 npz 里 50Hz→repeat 的块状标签（后者与 5ms 格点目标矛盾、平滑标签成死代码）。
        bnd_target = ly["score"]["boundary"]
        # 第七轮审查 Q1（P0）：boundary_logits/target 是 [B,T]，frame_mask 返回
        # [B,1,T]。直接相乘右对齐广播成 [B,B,T] → 等长批次梯度放大约 B 倍、
        # 变长批次跨样本混权。必须 squeeze(1) 到 [B,T] 再逐帧相乘。
        bnd_mask = frame_mask(batch["valid_len"], bnd_target.shape[-1]).squeeze(1)
        bnd_loss = ((F.binary_cross_entropy_with_logits(
            ly["boundary_logits"], bnd_target, reduction="none"
        ) * bnd_mask).sum() / (bnd_mask.sum() + 1e-8))
        # SSL 辅助监督仍是 50Hz：把 200Hz content 池化到 T50 再对齐 ssl_pooled/reliable。
        ssl_pred = model.lyric_entry.project_ssl(ly["content"])
        ssl_pred = F.adaptive_avg_pool1d(ssl_pred, batch["ssl_pooled"].shape[-1])
        ssl_target = batch["ssl_pooled"]  # [B, d_model, T50]
        ssl_mask = batch["reliable"].unsqueeze(1)  # [B,1,T50] 可靠区间
        ssl_mse = ((ssl_pred - ssl_target) ** 2 * ssl_mask).sum() / (
            ssl_mask.sum() * ssl_pred.shape[1] + 1e-8
        )
        adv = entry_adv_loss(model.disc, feat_audio, ly["content"], cfg.train.grl_alpha,
                             valid_len=batch["valid_len"])
        # 全量200Hz：f0/voicing 监督用 200Hz 真值（不再用抹平边界的 f0_50）。
        aux = model.score_encoder.auxiliary_losses(
            ly["score"]["dur_pred"], batch["phn_dur"],
            ly["score"]["f0_pred"], ly["score"]["voicing_pred"],
            batch["f0"], batch["voicing"],
            voicing_logits=ly["score"].get("voicing_logits"),
            phn_id=batch["phn_id"],
            valid_len=batch["valid_len"],
        )
        loss = (
            mel_loss + cfg.train.lam_bnd * bnd_loss + cfg.train.lam_ssl * ssl_mse
            + cfg.train.lam_adv * adv + cfg.train.lam_f0 * (aux["f0"] + aux["voicing"] + 0.1 * aux["dur"])
        )
        metrics = {
            "acoustic": mel_loss.item(), "boundary": bnd_loss.item(),
            "ssl_aux": ssl_mse.item(), "adv": adv.item(),
            "f0_aux": aux["f0"].item(), "dur_aux": aux["dur"].item(),
        }
        metrics.update(extra)
        return loss, metrics
    return step_fn


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__), __doc__)
    args = p.parse_args()
    cfg, dataset, loader, model = build(args)
    # FINAL_PLAN §4：冻结即真冻结。教师（decoder/audio_entry/spk_encoder/vocoder）
    # 不仅要 requires_grad=False，还必须 eval，否则 Trainer.run 的 model.train()
    # 会重新激活它们的 Dropout 0.1，让分布匹配/配对蒸馏的教师表征带噪。
    frozen_modules = [model.decoder, model.audio_entry]
    for _m in (getattr(model, "spk_encoder", None),
               getattr(model, "identity_bridge", None),
               getattr(model, "domain_adapter", None)):
        if _m is not None:
            frozen_modules.append(_m)
    # P0-1：vocoder/voc_disc/highfreq 统一冻结（原清单漏了 voc_disc/highfreq，
    # 它们的悬空 grad 会计入裁剪范数）。
    backend_frozen = freeze_for_acoustic_training(model)
    frozen_modules = frozen_modules + backend_frozen
    set_requires_grad(frozen_modules, False)
    # 审查 P1-3：decoder.boundary_head 挂 200Hz h2 上，批4c 的设计意图是它可训以
    # 学习边界特征。整体冻结 decoder 会连带冻结它（探针实测 requires_grad=False），
    # 使 BCE 只能塑造上游特征、头本身是固定随机投影。这里单独解冻。
    # 专家轮次修复（2026-12-16）：开启 use_short_loss 时 short_head 也必须解冻并进
    # optimizer，否则短时损失训练的是固定随机头（只向 h2 灌噪声梯度）。
    aux_heads = [model.decoder.boundary_head]
    set_requires_grad([model.decoder.boundary_head], True)
    if getattr(model.decoder, "short_head", None) is not None:
        set_requires_grad([model.decoder.short_head], True)
        aux_heads.append(model.decoder.short_head)
    eval_frozen_modules(model, frozen_modules)
    for h in aux_heads:
        h.train()   # explicit decoder.eval() 会连带 eval 它们，恢复
    set_requires_grad([model.score_encoder, model.lyric_entry, model.disc], True)
    backend_frozen = backend_frozen + freeze_legacy_unused(model)
    # 审查 P0-1：boundary_head 在上面单独解冻，必须同步进 optimizer——否则它
    # requires_grad=True 却永不更新，梯度还会越过 zero_grad 累积并进入裁剪范数幻影。
    trainable = [model.score_encoder, model.lyric_entry, model.disc, *aux_heads]
    opt = AdamW(
        params_of(*trainable),
        lr=cfg.train.lr, weight_decay=cfg.train.weight_decay,
    )
    assert_trainable_matches_optimizer(model, opt, context="step2")
    out = default_out(args, "step2_lyric_bridge")
    step_fn = make_step_fn()
    scheduler, eval_loader, eval_kwargs = build_acoustic_train_extras(cfg, dataset, opt)
    # 显式清单传给 Trainer：其在 model.train() 之后会再次 eval，避免被覆盖
    trainer = Trainer(cfg, model, opt, out, device=torch.device(args.device),
                      frozen_modules=frozen_modules,
                      train_modules=[model.decoder.boundary_head],
                      scheduler=scheduler, eval_loader=eval_loader,
                      eval_fn=step_fn, **eval_kwargs)
    stats = trainer.run(loader, step_fn, ckpt_name="lyric_bridge.pt")
    with open(os.path.join(out, "train_stats.json"), "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in stats.items() if k != "history"}, fh, indent=2)
    print(f"[step2] 完成，sec/step={stats['sec_per_step']:.4f}，目录={out}")


if __name__ == "__main__":
    main()
