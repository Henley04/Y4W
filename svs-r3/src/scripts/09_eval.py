#!/usr/bin/env python3
"""验收辅助（结构代理指标，不能替代母语者听写 ABX）：

1) 边界分类准确率（精标）：歌词入口是否把时序信息学进去。
2) 编辑响应性：单改一个辅音提前量（用音素时长边界平移近似），检查边界头输出单调移动、
   其余位置变化小；同时给出人耳可感知步长需另行心理声学标定的说明。
3) 双入口归因：分别计算「仅乐谱」与「音频入口」的 80维 log-mel acoustic 重建，报告差值；
   若音频入口持续变好而仅乐谱不动，按方案应缩窄瓶颈/增加桥接样本，而不是堆 SSL 预训练。
维度一致性（P2 修复 2026-12-16）：gate 特征 npz 的 ssl_pooled 通道维必须与
cfg.model.d_model 一致，否则 collate 按 (B, d_model, T) 广播会 ValueError（如 base
d_model=192 的特征喂 15h d_model=128 配置）。本脚本对 ssl_pooled 做自适应：大于
d_model 截断、小于补零，并在报告 _meta 中注明。推荐做法仍是按目标配置重新生成
gate 特征（01_extract_features 用同一 config）；ssl_pooled 不参与 09_eval 任何
前向（evaluate 只消费 ssl_units），故截断不影响指标语义。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from scripts_common import add_common_args, build, default_out
from svs.data.dataset import SVSDataset, collate


def _fit_ssl_pooled(item, cfg, note):
    """ssl_pooled 维度自适应（P2 修复 2026-12-16）。

    gate 特征 npz 的 ssl_pooled 可能按其它 d_model 生成（如 base 192 vs 15h 128），
    collate 按 (B, cfg.model.d_model, T) 建缓冲后硬广播 → ValueError。这里大于
    d_model 截断、小于补零对齐当前配置；事件记入 note 供报告 _meta 注明。
    ssl_pooled 不被 09_eval 前向消费（evaluate 只用 ssl_units），截断不影响指标。
    """
    sp = item.get("ssl_pooled") if isinstance(item, dict) else None
    if not isinstance(sp, np.ndarray):
        return
    d = int(cfg.model.d_model)
    src_dim = int(sp.shape[0])
    if src_dim == d:
        return
    if src_dim > d:
        item["ssl_pooled"] = np.ascontiguousarray(sp[:d])
    else:
        pad = np.zeros((d - src_dim,) + tuple(sp.shape[1:]), dtype=sp.dtype)
        item["ssl_pooled"] = np.concatenate([sp, pad], axis=0)
    note["adjusted"] = note.get("adjusted", 0) + 1
    dims = note.setdefault("src_dims", [])
    if src_dim not in dims:
        dims.append(src_dim)


@torch.no_grad()
def evaluate(model, cfg, batch):
    model.eval()
    spk = model.speaker_embedding(batch=batch)
    # 全量200Hz：边界头挂 decoder.h2，boundary 标签/边界头均为 200Hz。
    ly = model.forward_lyric_200(
        batch["phn_id"], batch["phn_dur"], batch["note_pitch"],
        batch["f0"], batch["voicing"], spk, return_boundary=True,
        target_frames=batch["acoustic"].shape[-1],
        valid_len=batch.get("valid_len"),
    )
    pred = (torch.sigmoid(ly["boundary_logits"]) > 0.5).float()
    # valid_len 本身是 200Hz 帧数，boundary 同为 200Hz，无需 //ds_factor。
    valid = torch.arange(batch["boundary"].shape[-1], device=pred.device)[None, :] < (
        batch["valid_len"]
    )[:, None]
    bnd_acc = ((pred == batch["boundary"]).float() * valid).sum().item() / (valid.sum().item() + 1e-8)

    # 编辑响应性：按硬指标 30ms 编辑 —— 200Hz 下 30ms = 6 帧。
    # 第一个音素时长 −6 帧、第二个 +6 帧（模拟辅音提前 30ms），保持总时长守恒。
    edit_frames = int(round(0.030 * 200))  # = 6
    shifted = batch["phn_dur"].clone()
    shifted[:, 0] = torch.clamp(shifted[:, 0] - edit_frames, min=1)
    shifted[:, 1] = shifted[:, 1] + edit_frames
    ly2 = model.forward_lyric_200(
        batch["phn_id"], shifted, batch["note_pitch"],
        batch["f0"], batch["voicing"], spk, return_boundary=True,
        target_frames=batch["acoustic"].shape[-1],
        valid_len=batch.get("valid_len"),
    )
    d = (torch.sigmoid(ly2["boundary_logits"]) - torch.sigmoid(ly["boundary_logits"])).abs()
    radius200 = cfg.model.boundary_radius * cfg.model.ds_factor  # 200Hz 边界窗口
    affected = d[:, : max(edit_frames, radius200 * 4)].mean().item()
    elsewhere = d[:, radius200 * 4 + edit_frames :].mean().item()

    # 双入口归因。审查 P2-2：旧 `forward_audio` 走 legacy 50Hz 主干，与 200Hz
    # 歌词入口架构不同，归因被 P0-1 的路径失配混淆。改用同构的 forward_audio_200
    # （音频 SSL 上采样到 200Hz 后喂同一条 decoder.forward_200），使归因只反映
    # 「音频内容 vs 仅乐谱」的条件差异，而非帧率/感受野差异。
    audio = model.forward_audio_200(
        batch["ssl_units"], batch["f0"], batch["voicing"], spk,
        target_frames=batch["acoustic"].shape[-1],
        valid_len=batch.get("valid_len"))
    score_only_mel = F.l1_loss(ly["acoustic"], batch["acoustic"]).item()
    audio_mel = F.l1_loss(audio["acoustic"], batch["acoustic"]).item()
    return {
        "boundary_acc": round(bnd_acc, 4),
        "edit_affected_change": round(affected, 5),
        "edit_elsewhere_change": round(elsewhere, 5),
        "edit_selectivity": round(affected / (elsewhere + 1e-8), 3),
        "score_only_l1": round(score_only_mel, 4),
        "audio_entry_l1": round(audio_mel, 4),
        "attribution": "仅乐谱未改善" if score_only_mel > audio_mel * 1.5 else "仅乐谱接近音频入口",
    }


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__), __doc__)
    args = p.parse_args()
    # 审查 P2-6：build() 内已按 args.ckpt 加载，旧代码在此重复 load_ckpt（无害冗余）。
    cfg, dataset, loader, model = build(args)
    out = default_out(args, "eval")
    os.makedirs(out, exist_ok=True)

    # 按四格分桶报告（合成数据用 bucket 字段；真实数据依赖 00 审计结果）
    report = {}
    # 第八轮 F8（P2）：评测必须用无增广视图，否则测的是抖动/移调后的条件。
    eval_ds = dataset.clone_without_augment() if hasattr(dataset, "clone_without_augment") else dataset
    # ssl_pooled 维度自适应（P2 修复 2026-12-16）：真实数据的 __getitem__ 每次从
    # npz 重新加载，故必须在取件后、collate 前逐件适配 cfg.model.d_model。
    dim_note = {}

    def get_item(i):
        it = eval_ds[i]
        _fit_ssl_pooled(it, cfg, dim_note)
        return it

    if args.synthetic and hasattr(eval_ds, "items") and "bucket" in eval_ds.items[0]:
        groups = {}
        for i, it in enumerate(eval_ds.items):
            groups.setdefault(str(it["bucket"]), []).append(i)
        for g, idxs in groups.items():
            b = collate([get_item(i) for i in idxs[: cfg.train.batch_size]], cfg)
            b = {k: v for k, v in b.items() if torch.is_tensor(v)}
            report[g] = evaluate(model, cfg, b)
    else:
        b = collate([get_item(i) for i in range(min(cfg.train.batch_size, len(eval_ds)))], cfg)
        b = {k: v for k, v in b.items() if torch.is_tensor(v)}
        report["all"] = evaluate(model, cfg, b)

    if dim_note:
        report["_meta"] = {
            "ssl_pooled_dim_adaptation": {
                "target_d_model": int(cfg.model.d_model),
                "adjusted_items": dim_note.get("adjusted", 0),
                "src_dims": dim_note.get("src_dims", []),
                "note": ("gate 特征 ssl_pooled 通道维与 cfg.model.d_model 不一致，已按配置"
                         "截断/补零对齐；ssl_pooled 不参与 09_eval 前向（evaluate 只消费 "
                         "ssl_units），指标不受影响。建议按目标配置重新生成 gate 特征。"),
            }
        }

    table = os.path.join(out, "eval.json")
    with open(table, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print("[eval]", json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
