#!/usr/bin/env python3
"""Step 4：配对朗读 + 长尾采样消融（对照组，不是主依赖）。

模式：unpaired / shuffled / same / longtail / paired。打乱配对对照必须同批跑。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import WeightedRandomSampler

from scripts_common import (
    add_common_args, build, default_out, params_of, set_requires_grad,
    build_acoustic_train_extras, _CfgCollate, assert_trainable_matches_optimizer,
    freeze_for_acoustic_training, configure_spk_encoder, freeze_legacy_unused,
)
from svs.train.losses import frame_mask, acoustic_reconstruction
from svs.train.trainer import Trainer


def _pair_loss(ly_content, teacher, batch, cfg):
    # 全量200Hz：歌词入口 content 已是 200Hz；reliable 为 50Hz，需上采样对齐。
    reliable = torch.nn.functional.interpolate(
        batch["reliable"].unsqueeze(1), size=ly_content.shape[-1], mode="nearest"
    )
    mask = reliable * frame_mask(batch["valid_len"], ly_content.shape[-1])
    return ((ly_content - teacher) ** 2 * mask).sum() / (
        mask.sum() * ly_content.shape[1] + 1e-8
    )


def make_step_fn(mode):
    def step_fn(model, batch, cfg, step):
        spk = model.speaker_embedding(batch=batch)
        # 全量200Hz：歌词入口 content 走 200Hz；teacher 为 50Hz，配对前上采样对齐。
        ly = model.forward_lyric_200(
            batch["phn_id"], batch["phn_dur"], batch["note_pitch"],
            batch["f0"], batch["voicing"], spk, return_boundary=False,
            target_frames=batch["acoustic"].shape[-1],
            valid_len=batch.get("valid_len"),
        )
        mask = frame_mask(batch["valid_len"], batch["acoustic"].shape[-1])
        mel_loss, _ = acoustic_reconstruction(ly["acoustic"], batch["acoustic"], cfg=cfg, mask=mask)
        loss = mel_loss
        metrics = {"acoustic": mel_loss.item()}

        def _teacher(ssl):
            # 音频入口 50Hz -> 200Hz，与歌词入口 content 同分辨率才能做配对蒸馏。
            feat = model.audio_entry(ssl).detach()
            return torch.nn.functional.interpolate(feat, size=ly["content"].shape[-1], mode="nearest")

        if mode == "paired":
            # 同批对照：同一 batch / 同一权重下同时算同词与打乱配对，给出可归因的差值
            same = _pair_loss(ly["content"], _teacher(batch["ssl_units"]), batch, cfg)
            shuf = _pair_loss(
                ly["content"], _teacher(torch.roll(batch["ssl_units"], 1, dims=0)), batch, cfg
            )
            loss = loss + cfg.train.lam_ssl * same
            metrics.update({"same_pair": same.item(), "shuffled_pair": shuf.item(),
                            "shuffled_minus_same": (shuf - same).item()})
        elif mode != "unpaired":
            if mode in ("same", "longtail"):
                read_ssl = batch["ssl_units"]
            elif mode == "shuffled":
                read_ssl = torch.roll(batch["ssl_units"], shifts=1, dims=0)
            else:
                raise ValueError(mode)
            pair_loss = _pair_loss(ly["content"], _teacher(read_ssl), batch, cfg)
            loss = loss + cfg.train.lam_ssl * pair_loss
            metrics["pair_loss"] = pair_loss.item()
        return loss, metrics
    return step_fn


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__), __doc__)
    p.add_argument("--mode", choices=["unpaired", "shuffled", "same", "longtail", "paired"], default="paired")
    args = p.parse_args()
    cfg, dataset, loader, model = build(args)
    if args.mode == "longtail":
        # P0-2：longtail 分支重建 loader 时必须只用训练 ids（排除验证集），
        # 否则这条分支会绕过 build() 的互斥切分，验证样本重新混入训练。
        from torch.utils.data import DataLoader, Subset
        train_ids = list(getattr(dataset, "_train_ids", range(len(dataset))) or range(len(dataset)))
        train_ds = Subset(dataset, train_ids)
        weights = [3.0 if str(dataset.items[i].get("bucket", "")) == "high_fast" else 1.0
                   for i in train_ids]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        loader = DataLoader(
            train_ds, batch_size=cfg.train.batch_size, sampler=sampler,
            collate_fn=_CfgCollate(cfg),
            drop_last=len(train_ds) >= cfg.train.batch_size,
        )
    set_requires_grad(
        [model.score_encoder, model.lyric_entry, model.decoder], True
    )
    set_requires_grad([model.audio_entry, model.disc], False)
    backend_frozen = freeze_for_acoustic_training(model) + freeze_legacy_unused(model)
    # §2 顺序依赖（审查 P2）：配对消融不研究音色编码器，默认冻结避免联合训练污染对比。
    spk_mode = str(getattr(cfg.train, "spk_mode", "frozen")).lower()
    spk_frozen = configure_spk_encoder(model, cfg, spk_mode)
    backend_frozen = backend_frozen + spk_frozen
    trainable = [model.score_encoder, model.lyric_entry, model.decoder]
    route = str(getattr(model, "speaker_route", "legacy"))
    if route == "pretrained_external":
        if getattr(model, "identity_bridge", None) is not None:
            trainable = trainable + [model.identity_bridge]
    elif spk_mode == "joint":
        trainable = trainable + [model.spk_encoder]
    base_lr = cfg.train.lr * 0.3
    if route != "pretrained_external" and spk_mode == "low_lr":
        spk_lr = base_lr * float(getattr(cfg.train, "spk_lr_ratio", 0.05))
        opt = AdamW(
            [{"params": params_of(*trainable), "lr": base_lr},
             {"params": params_of(model.spk_encoder), "lr": spk_lr}],
            lr=base_lr, weight_decay=cfg.train.weight_decay,
        )
    else:
        opt = AdamW(params_of(*trainable), lr=base_lr,
                    weight_decay=cfg.train.weight_decay)
    assert_trainable_matches_optimizer(model, opt, context="step4")
    out = default_out(args, f"step4_{args.mode}")
    step_fn = make_step_fn(args.mode)
    scheduler, eval_loader, eval_kwargs = build_acoustic_train_extras(cfg, dataset, opt)
    trainer = Trainer(cfg, model, opt, out, device=torch.device(args.device),
                      frozen_modules=backend_frozen,
                      scheduler=scheduler, eval_loader=eval_loader,
                      eval_fn=step_fn, **eval_kwargs)
    stats = trainer.run(loader, step_fn, ckpt_name="ablation.pt")
    with open(os.path.join(out, "ablation_stats.json"), "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in stats.items() if k != "history"}, fh, indent=2)
    print(f"[step4:{args.mode}] 完成，目录={out}")


if __name__ == "__main__":
    main()
