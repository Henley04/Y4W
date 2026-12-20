#!/usr/bin/env python3
"""Step 5（可选）：可靠性前置检查 —— 帧级置信度 vs 实际误差曲线。

若高音区明显偏离对角线，不加不确定度头，保留"按任务屏蔽 + 长尾采样"。
没有已训练的置信度头时，脚本保守地给出"不启用"结论。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

from scripts_common import add_common_args, build, default_out
from svs.config import load_config, resolve_config_path
from svs.data.dataset import SVSDataset


@torch.no_grad()
def collect(model, cfg, dataset, device):
    model.eval()
    rows = []
    for i in range(min(len(dataset), cfg.train.batch_size * 8)):
        b = dataset[i]
        # 全量200Hz：高音区分桶直接用 200Hz 的 f0（与 03/04 真值口径一致），
        # 不再用 f0_50 + np.repeat（后者是旧的 50Hz 口径遗留）。
        keys = ["phn_id", "phn_dur", "note_pitch", "f0", "voicing", "ref_mel", "acoustic"]
        if "ref_spk_raw" in b:
            keys.append("ref_spk_raw")
        batch = {k: torch.as_tensor(b[k])[None].to(device) for k in keys}
        spk = model.speaker_embedding(batch=batch)
        # 全量200Hz：forward_lyric_200 输出 200Hz acoustic，与 batch acoustic 对齐。
        out = model.forward_lyric_200(
            batch["phn_id"], batch["phn_dur"], batch["note_pitch"],
            batch["f0"], batch["voicing"], spk, return_boundary=False,
            return_unc=bool(cfg.model.use_uncertainty),
            target_frames=batch["acoustic"].shape[-1],
        )
        err = (out["acoustic"] - batch["acoustic"]).abs().mean(1).squeeze(0).cpu().numpy()
        if "logvar" in out:
            conf = torch.sigmoid(-out["logvar"]).squeeze(0).squeeze(0).cpu().numpy()
            conf = np.broadcast_to(conf, err.shape)
        else:
            # 无置信度头时不能用误差反推置信度（循环论证）；返回 None 让上层保守判定
            rows.append((None, err, np.zeros(len(err), dtype=bool)))
            continue
        f200 = batch["f0"].squeeze(0).cpu().numpy()
        voiced = f200[f200 > 0]
        if len(voiced):
            hi = f200 > np.percentile(voiced, 75)
        else:
            hi = np.zeros_like(f200, dtype=bool)
        # f0 与 err 同为 200Hz，直接对齐（无需 np.repeat / ds_factor 展开）
        hi = hi[: len(err)]
        if len(hi) < len(err):
            hi = np.pad(hi, (0, len(err) - len(hi)))
        rows.append((conf, err, hi))
    return rows


def reliability(rows, n_bins=10):
    if not rows or rows[0][0] is None:
        return [], 0.0, False
    confs = np.concatenate([r[0] for r in rows])
    errs = np.concatenate([r[1] for r in rows])
    edges = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (confs >= lo) & (confs < hi)
        if m.sum() == 0:
            continue
        out.append({"bin": [float(lo), float(hi)], "n": int(m.sum()),
                    "conf": float(confs[m].mean()), "err": float(errs[m].mean())})
    # 高声区：误差是否系统性高于同等置信度下的整体误差
    hi_err = np.concatenate([r[1][r[2]] for r in rows if r[2].any()])
    all_err = np.concatenate([r[1] for r in rows])
    dev = float(hi_err.mean() - all_err.mean()) if len(hi_err) else 0.0
    return out, dev, True


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__), __doc__)
    args = p.parse_args()
    cfg = load_config(resolve_config_path(args.config), args.overrides)
    out = default_out(args, "step5_reliability")
    os.makedirs(out, exist_ok=True)
    ds = SVSDataset(manifest=args.manifest, cfg=cfg, synthetic=args.synthetic, n_items=args.n_items)
    # 第八轮 F8（P2）：06 是评测，禁用训练期增广。
    ds = ds.clone_without_augment() if hasattr(ds, "clone_without_augment") else ds
    model = build(args, need_model=True)[3]   # build() 内已按 --ckpt 加载，勿重复加载
    rows = collect(model, cfg, ds, torch.device(args.device))
    curve, dev, measurable = reliability(rows)
    if not measurable:
        decision = "无已训练的置信度头，无法评估可靠性；保守不启用，采用按任务屏蔽 + 长尾采样"
    elif dev > 0.02:
        decision = "高音区偏离对角线，不启用不确定度头；采用按任务屏蔽 + 长尾采样"
    else:
        decision = "可靠性曲线达标，可小范围试验不确定度头"
    report = {
        "has_confidence_head": bool(cfg.model.use_uncertainty),
        "reliability_measurable": measurable,
        "high_pitch_error_deviation": dev,
        "curve": curve,
        "decision": decision,
    }
    with open(os.path.join(out, "reliability.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    if not measurable:
        print("[step5] 无置信度头，跳过可靠性曲线绘图")
    else:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            xs = [c["conf"] for c in curve]; ys = [c["err"] for c in curve]
            if not ys:
                raise RuntimeError("无可靠性数据可绘图")
            plt.figure(figsize=(5, 5)); plt.plot(xs, ys, "o-", label="measured")
            plt.plot([0, 1], [min(ys), min(ys)], "--", label="baseline")
            plt.xlabel("confidence"); plt.ylabel("frame error"); plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(out, "reliability.png")); plt.close()
        except Exception as exc:
            print("[warn] 绘图跳过:", exc)
    print("[step5]", decision, "deviation=", round(dev, 4))


if __name__ == "__main__":
    main()
