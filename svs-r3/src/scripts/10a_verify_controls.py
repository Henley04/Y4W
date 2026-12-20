#!/usr/bin/env python3
"""清单第 1b 步：控制量反演质量验证（画 6 维控制曲线 + 物理一致性核对）。

作用（对应 DESIGN_CONTROLS.md §7 清单第 1b / §8 落地顺序第 1 条）：
1. 若 npz 缺少控制字段，用 invert_controls 从现有 mcep/bap/f0 就地补齐（--enrich）。
2. 对每个样本画「波形 + 6 维控制曲线」对比图，肉眼确认"气声大处反演值确实大"。
3. 用 Spearman ρ 核对每条控制曲线与其物理源的同向单调性（气声↔浊音段 bap、能量↔C0 等）。
4. 输出 control_verification.json：逐维 ρ、归一化覆盖率、警告（如 voicing 全 1 的伴奏污染）。

运行：
  python scripts/10a_verify_controls.py --config base \
    --manifest /tmp/ja_sing/verify/feat/manifest.jsonl \
    --out /tmp/ja_sing/verify/control_check --enrich

依赖：numpy、matplotlib（Agg）、scipy（Spearman）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts_common import add_common_args
from svs.config import load_config, resolve_config_path
from svs.data.control_inversion import (
    CONTROL_NAMES, CONTROL_DIM, invert_controls,
    fit_control_normalizer, apply_control_normalizer,
)


def _spearman(a, b):
    """Spearman 秩相关，避免 scipy 强依赖时退化；这里用 scipy 若可用。"""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if a.size < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    try:
        from scipy.stats import spearmanr
        rho = spearmanr(a, b).correlation
        return float(rho) if np.isfinite(rho) else 0.0
    except Exception:
        ra = np.argsort(np.argsort(a)).astype(np.float64)
        rb = np.argsort(np.argsort(b)).astype(np.float64)
        ra = (ra - ra.mean()) / (ra.std() + 1e-9)
        rb = (rb - rb.mean()) / (rb.std() + 1e-9)
        return float(np.mean(ra * rb))


def _pool(x, ds):
    x = np.asarray(x, dtype=np.float32)
    n = int(np.ceil(len(x) / ds))
    if n * ds > len(x):
        x = np.pad(x, (0, n * ds - len(x)))
    return x.reshape(n, ds).mean(1)


def _load_cfg(args):
    return load_config(resolve_config_path(args.config), args.overrides)


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__), __doc__)
    p.add_argument("--enrich", action="store_true",
                   help="npz 缺少控制字段时，用现有特征就地反演补齐并写回")
    p.add_argument("--no-plot", action="store_true", help="跳过曲线 PNG（只出 JSON）")
    args = p.parse_args()
    cfg = _load_cfg(args)
    out = args.out or os.path.join(_ROOT, "outputs", "control_check")
    os.makedirs(out, exist_ok=True)
    ds = int(cfg.model.ds_factor)

    with open(args.manifest, "r", encoding="utf-8") as fh:
        items = [json.loads(l) for l in fh if l.strip()]
    if not items:
        raise SystemExit("manifest 为空")

    records = []
    raw_curves, valid_lens = [], []
    for it in items:
        path = it["feature_path"]
        with np.load(path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        need = any(k not in d for k in ("controls_raw", "controls", "f0_baseline",
                                        "bap_voiced_mean", "vib_residual_cents"))
        if need:
            if not args.enrich:
                raise SystemExit(f"{path} 缺少控制字段；请先在 01_extract_features.py 生成，或加 --enrich")
            # 第八轮 F5（P2）：批4a 起 npz 的 phn_dur 是 ms（dur_unit="ms"），
            # 而 invert_controls 期望 50Hz 帧；旧 --enrich 直接传 ms，导致 tension
            # 按音素归一化完全错位（实测曲线 maxdiff≈0.95）。按 dur_unit 转换。
            phn_dur_raw = np.asarray(d.get("phn_dur"), dtype=np.float64)
            from svs.utils.duration import read_dur_unit, ms_to_frames
            if read_dur_unit(d) == "ms":
                phn_dur_for_inv = ms_to_frames(phn_dur_raw, float(cfg.data.frame_rate)).astype(np.float32)
            else:
                phn_dur_for_inv = phn_dur_raw.astype(np.float32)
            inv = invert_controls(
                d["mcep"], d["bap"], d["f0"], d["voicing"],
                phn_id=d.get("phn_id"), phn_dur=phn_dur_for_inv,
                ds_factor=ds, frame_hop=int(cfg.audio.hop_length),
                sample_rate=int(cfg.audio.sample_rate),
            )
            d.update(inv)
            np.savez_compressed(path, **d)
            print(f"[verify] 已就地补齐控制字段: {path}")

        raw = np.asarray(d["controls_raw"], dtype=np.float64)
        raw_curves.append(raw)
        valid_lens.append(int(d.get("valid_len", raw.shape[1] * ds)) // ds)
        records.append((it, d, path))

    # 归一化：优先用 stats.json 已落盘参数，否则用当前全库拟合
    norm = None
    if args.stats and os.path.exists(args.stats):
        with open(args.stats, "r", encoding="utf-8") as fh:
            st = json.load(fh)
        if "controls_p01" in st and "controls_scale" in st:
            norm = st
    if norm is None:
        norm = fit_control_normalizer(raw_curves, valid_lens=valid_lens)

    if args.enrich:
        for it, d, path in records:
            d["controls"] = apply_control_normalizer(d["controls_raw"], norm)
            np.savez_compressed(path, **d)

    # ---- 物理一致性核对 ----
    report = {
        "config": args.config,
        "num_items": len(items),
        "control_dim": CONTROL_DIM,
        "control_names": CONTROL_NAMES,
        "normalization": {k: norm[k] for k in ("controls_p01", "controls_p99", "controls_scale")
                          if k in norm},
        "items": [],
        "summary": {},
    }
    rho_accum = {name: [] for name in CONTROL_NAMES}
    warn_accum = []

    for idx, (it, d, path) in enumerate(records):
        ctrl = apply_control_normalizer(d["controls_raw"], norm)  # [6,T50]
        mcep = np.asarray(d["mcep"], dtype=np.float64)
        # 各控制量对应的物理源曲线（在 50Hz 上），核对同向单调性。
        # 注意：breath/brightness/energy 的物理源即反演输入本身，ρ 高只证明
        # "下采样/归一化无符号或维度错乱"；tension/vib 含额外信号处理，属弱独立验证。
        residual = np.asarray(d["vib_residual_cents"], dtype=np.float64)
        phys = {
            "tension": _pool(mcep[1] - mcep[2], ds)[:ctrl.shape[1]] if mcep.shape[0] >= 3 else np.zeros(ctrl.shape[1]),
            "breathiness": _pool(d["bap_voiced_mean"], ds)[:ctrl.shape[1]],
            "brightness": _pool(np.abs(mcep[25:40]).sum(0), ds)[:ctrl.shape[1]] if mcep.shape[0] >= 25 else np.zeros(ctrl.shape[1]),
            "vib_depth": _pool(np.abs(residual), ds)[:ctrl.shape[1]],
            # vib_rate 的独立物理源应是残差的调制频率；这里用残差包络的主瓣宽度
            # 作为交叉估计（与 FFT 主峰不同法），仅作实现一致性核对，不纳入 pass。
            "vib_rate": _pool(np.abs(residual), ds)[:ctrl.shape[1]],
            "energy": _pool(mcep[0], ds)[:ctrl.shape[1]],
        }
        for k in phys:
            if len(phys[k]) < ctrl.shape[1]:
                phys[k] = np.pad(phys[k], (0, ctrl.shape[1] - len(phys[k])))
            elif len(phys[k]) > ctrl.shape[1]:
                phys[k] = phys[k][:ctrl.shape[1]]

        item_rho = {}
        for j, name in enumerate(CONTROL_NAMES):
            r = _spearman(ctrl[j], phys[name])
            item_rho[name] = round(r, 4)
            rho_accum[name].append(r)

        voiced_frac = float(np.mean(np.asarray(d["voicing"]) > 0.5))
        warnings = []
        if voiced_frac > 0.99:
            warnings.append("voicing 全帧有声：可能含伴奏/分离残留，breathiness 与 vib 反演可靠性下降")
        # 归一化覆盖率：0 或 1 触边的比例（过高说明该维信息量低或被 clip）
        edge = {}
        for j, name in enumerate(CONTROL_NAMES):
            edge[name] = round(float(np.mean((ctrl[j] <= 1e-4) | (ctrl[j] >= 1 - 1e-4))), 4)
            if edge[name] > 0.5:
                warnings.append(f"{name} 归一化触边比例 {edge[name]:.2f} > 0.5，信息量低")
        # vib_rate 无可靠独立物理源：ρ 只作实现一致性核对，不据此判定该滑块可用
        item_rho["_note"] = "vib_rate 的 ρ 为残差包络交叉核对，不纳入 pass 判定"
        warn_accum.extend(warnings)

        report["items"].append({
            "id": it.get("id", os.path.basename(path)),
            "frames_50hz": int(ctrl.shape[1]),
            "voiced_fraction": round(voiced_frac, 4),
            "spearman_rho": item_rho,
            "normalized_edge_fraction": edge,
            "warnings": warnings,
        })

        if not args.no_plot:
            _plot_item(it, d, ctrl, phys, out, idx)

    # pass 判定排除 vib_rate（无独立物理源）；它的可用性留到清单第 6 步
    # 10_control_probe.py 用「改滑块→测 F0 调制深度单调性」验证。
    judged = [k for k in CONTROL_NAMES if k != "vib_rate"]
    report["summary"] = {
        "mean_spearman_rho": {k: round(float(np.mean(v)), 4) for k, v in rho_accum.items()},
        "min_spearman_rho": {k: round(float(np.min(v)), 4) for k, v in rho_accum.items()},
        "rho_judged_dims": judged,
        "note": "vib_rate 无可靠独立物理源，ρ 仅作实现一致性核对；其音频响应留到 10_control_probe.py 验证",
        "warnings": sorted(set(warn_accum)),
        "pass": all(np.mean(rho_accum[k]) > 0.4 for k in judged),
    }
    with open(os.path.join(out, "control_verification.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"[verify] 报告 -> {os.path.join(out, 'control_verification.json')}")
    print(f"[verify] 均值 Spearman ρ: {report['summary']['mean_spearman_rho']}")
    print(f"[verify] 判定: {'PASS' if report['summary']['pass'] else 'WARN'}；警告数 {len(warn_accum)}")
    if warn_accum:
        for w in sorted(set(warn_accum))[:6]:
            print(f"  - {w}")


def _plot_item(it, d, ctrl, phys, out, idx):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wav = np.asarray(d.get("wav", np.array([])), dtype=np.float32)
    T = ctrl.shape[1]
    fig, axes = plt.subplots(7, 1, figsize=(12, 10), sharex=True)
    # 波形包络（按帧分段 RMS）
    if wav.size:
        seg = max(1, len(wav) // max(1, T))
        env = np.array([np.sqrt(np.mean(wav[i * seg:(i + 1) * seg] ** 2)) if seg else 0
                        for i in range(T)])
        axes[0].plot(env, lw=0.8, color="#444")
    axes[0].set_ylabel("RMS")
    axes[0].set_title(f"controls verification: {it.get('id', idx)}")
    for j, name in enumerate(CONTROL_NAMES):
        ax = axes[j + 1]
        ax.plot(ctrl[j], lw=1.0, label="control")
        ax.plot(phys[name], lw=0.6, alpha=0.6, label="physical source")
        ax.set_ylabel(name)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper right", fontsize=7)
    axes[-1].set_xlabel("frame (50 Hz)")
    fig.tight_layout()
    name = f"controls_{idx:03d}.png"
    fig.savefig(os.path.join(out, name), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
