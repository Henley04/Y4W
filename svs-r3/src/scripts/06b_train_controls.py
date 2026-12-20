#!/usr/bin/env python3
"""Step6（方案层#1）：训练第 6 旋钮 tension 的学习式 FiLM 控制层。

- 冻结整个主干（score_encoder/lyric_entry/decoder 主体/各 entry/disc/spk/vocoder/highfreq），
  只训练 ``model.decoder.style``（StyleCondition.film_low/film_high，ControlNet 式零初始化）。
- 条件来自 ``batch["controls"][:, 0, :]``（01 反演的 tension 曲线 [B,6,T50] 的第 0 维），
  插值到 200Hz 后作为逐帧 tension 注入 decoder.forward_200。这使 01 落盘的 6 维
  反演曲线第一次被训练消费（方案层#2：投入产出闭合）。
- 损失：
  1) 用真 tension 重建 mel 的 masked L1 —— 让 film 学会用 tension 修正声学；
  2) 对比项 max(0, recon(真 tension) - recon(batch 内打乱的错 tension) + margin) ——
     鼓励"用对张力比用错张力更好"，错误路径保留梯度，使 film 学到区分真/假 tension
     （子代理审查 P2：原用 tension=0 作对照，其梯度与主损失共线、无独立压力）。
- 两条硬契约由既有 smoke 门守护：tension=0 逐位恒等（结构性）、加载瞬间零调制。
- 需 cfg.model.use_style_condition=true 才存在 style 模块；否则本脚本直接报错退出。
"""
from __future__ import annotations

import argparse
import json
import os

import torch
import torch.nn.functional as F
from torch.optim import AdamW

from scripts_common import (
    add_common_args, build, default_out, params_of, set_requires_grad,
    freeze_for_acoustic_training, assert_trainable_matches_optimizer,
)
from svs.train.losses import frame_mask, acoustic_reconstruction


def make_step_fn():
    def step_fn(model, batch, cfg, step):
        T200 = batch["acoustic"].shape[-1]
        spk = model.speaker_embedding(batch=batch)
        # score 只前向一次（eval 冻结主干）
        score = model.score_encoder.forward_200(
            batch["phn_id"], batch["phn_dur"], batch["note_pitch"],
            target_frames=T200, use_pred_dur=False)
        fmask = model._frame_mask_200(batch["valid_len"], T200)
        content = model.lyric_entry.infer(score["frame_hidden"], mask=fmask)
        f0, vo = score["f0_pred"], score["voicing_pred"]
        mask = frame_mask(batch["valid_len"], T200)

        # tension 曲线 [B,T50] -> [B,T200]，signed 归一化到 [-1,1]：
        # 01 落盘的 controls 是 1%-99% 百分位映射到 [0,1]，这里中心化到 [-1,1]。
        t50 = batch["controls"][:, 0, :]
        t200 = F.interpolate(t50.unsqueeze(1), size=T200, mode="linear",
                             align_corners=False).squeeze(1)
        tension = 2.0 * t200 - 1.0

        recon_t, _ = acoustic_reconstruction(
            model.decoder.forward_200(content, f0, vo, spk, tension=tension,
                                      frame_mask=fmask)["acoustic"],
            batch["acoustic"], cfg=cfg, mask=mask)
        with torch.no_grad():
            recon_0, _ = acoustic_reconstruction(
                model.decoder.forward_200(content, f0, vo, spk, tension=0.0)["acoustic"],
                batch["acoustic"], cfg=cfg, mask=mask)
        # 子代理审查 P2：原对比项 `relu(recon_t - recon_0 + margin)` 中 recon_0 是
        # no_grad 常量（tension=0 逐位恒等、不经过 film），梯度与主损失严格共线，
        # 无「用对 tension 比用错更好」的独立压力。改用 **batch 内打乱的错误 tension**
        # 作对照，且错误路径**保留梯度**：hinge 激活时梯度 = (1+λ)∂recon_正确 − λ∂recon_错误，
        # film 被推着区分真/假 tension（错误张力应产生更大重建误差）。
        # B=1 时 wrong=correct → hinge=margin 常数、无区分梯度，安全退化。
        wrong_tension = torch.roll(tension, shifts=1, dims=0)
        recon_wrong, _ = acoustic_reconstruction(
            model.decoder.forward_200(content, f0, vo, spk, tension=wrong_tension)["acoustic"],
            batch["acoustic"], cfg=cfg, mask=mask)
        margin = float(getattr(cfg.train, "tension_margin", 0.01))
        lam_c = float(getattr(cfg.train, "lam_tension_contrast", 1.0))
        contrast = F.relu(recon_t - recon_wrong + margin)
        loss = recon_t + lam_c * contrast
        return loss, {
            "recon_with_tension": float(recon_t.detach()),
            "recon_without_tension": float(recon_0.detach()),
            "recon_wrong_tension": float(recon_wrong.detach()),
            "contrast": float(contrast.detach()),
        }
    return step_fn


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__), __doc__)
    args = p.parse_args()
    cfg, dataset, loader, model = build(args)
    if not bool(getattr(cfg.model, "use_style_condition", False)):
        raise SystemExit(
            "[06b][error] Step6 需 cfg.model.use_style_condition=true（decoder.style 不存在）；"
            "请加 --overrides model.use_style_condition=true"
        )
    if getattr(model.decoder, "style", None) is None:
        raise SystemExit("[06b][error] decoder.style 未构建，检查 use_style_condition")

    # 冻结整个模型，再只解冻 style（film_low/film_high）。
    for q in model.parameters():
        q.requires_grad_(False)
    set_requires_grad([model.decoder.style], True)
    backend_frozen = freeze_for_acoustic_training(model)  # 后端本就冻结，纳入 eval 清单
    # 第六轮 P2（实测推翻后加固）：eval_frozen_modules 的通用规则已把全冻结的
    # low_blocks/high_blocks 切 eval（实测 decoder 下 4 个 Dropout 均 training=False），
    # 但 decoder 自身因 style 可训保持 train。这里把冻结子模块显式加入 Trainer 的
    # frozen_modules，使 explicit eval 在每次 model.train() 后强制生效——防止未来
    # 改动让冻结子模块意外带可训参数时 dropout 复活（不改变当前数值行为）。
    frozen_for_trainer = list(backend_frozen) + [
        model.decoder.low_blocks, model.decoder.high_blocks,
    ]
    opt = AdamW(params_of(model.decoder.style), lr=cfg.train.lr * 0.5,
                weight_decay=cfg.train.weight_decay)
    # 一致性断言：可训参数(仅 style) == optimizer 参数；Trainer clip 只裁 opt 参数。
    assert_trainable_matches_optimizer(model, opt, context="step6_controls")

    out = default_out(args, "step6_controls")
    step_fn = make_step_fn()
    from svs.train.trainer import Trainer
    trainer = Trainer(cfg, model, opt, out, device=torch.device(args.device),
                      frozen_modules=frozen_for_trainer,
                      eval_fn=step_fn, eval_every=0)
    stats = trainer.run(loader, step_fn, ckpt_name="controls.pt")
    with open(os.path.join(out, "train_stats.json"), "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in stats.items() if k != "history"}, fh, indent=2)
    print(f"[step6] 完成；tension FiLM 已训练，目录={out}")


if __name__ == "__main__":
    main()
