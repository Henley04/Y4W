#!/usr/bin/env python3
"""Step 1：解码器预训练（音频入口）。无词标+有词标歌声 -> SSL 单元 -> 80维 log-mel 重建。

参考音色从同人异句取，防止模型把目标音频经 SSL 特征直送解码器。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from torch.optim import AdamW

from scripts_common import (
    add_common_args, build, default_out, params_of, set_requires_grad,
    build_acoustic_train_extras, assert_trainable_matches_optimizer,
    freeze_for_acoustic_training, configure_spk_encoder, freeze_legacy_unused,
)
from svs.train.losses import (frame_mask, acoustic_reconstruction,
                              onset_aware_reconstruction, short_time_loss)
from svs.train.trainer import Trainer


def make_step_fn():
    def step_fn(model, batch, cfg, step):
        spk = model.speaker_embedding(batch=batch)
        # 审查 P0-1：Step1 改走 200Hz 路径，与 Step2/3/部署共用 decoder.forward_200。
        # 旧 forward_audio（50Hz 主干+upsample）与部署路径 L1 差 7.6×，预训练无法迁移。
        out = model.forward_audio_200(
            batch["ssl_units"], batch["f0"], batch["voicing"], spk,
            target_frames=batch["acoustic"].shape[-1],
            return_unc=bool(cfg.model.use_uncertainty), return_aux=True,
            valid_len=batch.get("valid_len"),
        )
        mask = frame_mask(batch["valid_len"], batch["acoustic"].shape[-1])
        if bool(getattr(cfg.train, "use_onset_loss", False)) and "boundary" in batch:
            # 批4a：onset 加权 + mel delta，强化短音符/边界的时序响应。
            loss, metrics = onset_aware_reconstruction(
                out["acoustic"], batch["acoustic"], cfg=cfg,
                boundary=batch["boundary"], mask=mask,
                lam_delta=float(getattr(cfg.train, "lam_delta", 0.1)),
                onset_radius=int(getattr(cfg.train, "onset_radius", 2)),
                onset_boost=float(getattr(cfg.train, "onset_boost", 2.0)),
                logvar=out.get("logvar"), lam_unc=cfg.train.lam_unc,
            )
        else:
            loss, metrics = acoustic_reconstruction(
                out["acoustic"], batch["acoustic"], cfg=cfg,
                logvar=out.get("logvar"), lam_unc=cfg.train.lam_unc, mask=mask,
            )
        if "short_aux" in out and bool(getattr(cfg.train, "use_short_loss", False)):
            short_val = short_time_loss(out["short_aux"], batch["acoustic"], mask)
            loss = loss + float(getattr(cfg.train, "lam_short", 0.1)) * short_val
            metrics = dict(metrics)
            metrics["short_aux"] = float(short_val.detach())
        return loss, metrics
    return step_fn


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__), __doc__)
    args = p.parse_args()
    cfg, dataset, loader, model = build(args)
    set_requires_grad(
        [model.score_encoder, model.lyric_entry, model.disc], False
    )
    backend_frozen = freeze_for_acoustic_training(model) + freeze_legacy_unused(model)
    # §2 顺序依赖（审查 P2）：音色编码器默认冻结，须先 01d 预训练 + --spk-ckpt 加载。
    spk_mode = str(getattr(cfg.train, "spk_mode", "frozen")).lower()
    spk_frozen = configure_spk_encoder(model, cfg, spk_mode)
    backend_frozen = backend_frozen + spk_frozen
    route = str(getattr(model, "speaker_route", "legacy"))
    acoustic = [model.audio_entry, model.decoder]
    if route == "pretrained_external":
        # V2 S0：identity_bridge 可训并进入 optimizer 主参数组；adapter 已由 configure 冻结
        if getattr(model, "identity_bridge", None) is not None:
            acoustic = acoustic + [model.identity_bridge]
    elif spk_mode == "joint":
        acoustic = acoustic + [model.spk_encoder]
    if route != "pretrained_external" and spk_mode == "low_lr":
        # 分层 LR：主干用主 LR，音色编码器极低 LR（仅 01d 权重已加载时推荐）
        spk_lr = cfg.train.lr * float(getattr(cfg.train, "spk_lr_ratio", 0.05))
        opt = AdamW(
            [{"params": params_of(*acoustic), "lr": cfg.train.lr},
             {"params": params_of(model.spk_encoder), "lr": spk_lr}],
            lr=cfg.train.lr, weight_decay=cfg.train.weight_decay,
        )
    else:
        opt = AdamW(params_of(*acoustic), lr=cfg.train.lr,
                    weight_decay=cfg.train.weight_decay)
    assert_trainable_matches_optimizer(model, opt, context="step1")
    out = default_out(args, "step1_audio_decoder")
    step_fn = make_step_fn()
    scheduler, eval_loader, eval_kwargs = build_acoustic_train_extras(cfg, dataset, opt)
    trainer = Trainer(cfg, model, opt, out, device=torch.device(args.device),
                      frozen_modules=backend_frozen,
                      scheduler=scheduler, eval_loader=eval_loader,
                      eval_fn=step_fn, **eval_kwargs)
    stats = trainer.run(loader, step_fn, ckpt_name="decoder.pt")
    with open(os.path.join(out, "train_stats.json"), "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in stats.items() if k != "history"}, fh, indent=2)
    print(f"[step1] 完成，sec/step={stats['sec_per_step']:.4f}，目录={out}")


if __name__ == "__main__":
    main()
