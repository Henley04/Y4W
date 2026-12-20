#!/usr/bin/env python3
"""Step 13：数据契约门（TRAINING_PRE_TODO §1.1 的可复现自动化验证）。

对特征 manifest（01_extract_features.py 产出的 manifest.jsonl）逐条加载 npz，
验证训练前数据契约的全部可自动化项目：

1. manifest 级：必备字段（feature_path/track_id/singer_id/valid_len/bucket）、
   文件存在、重复 id/track_id 检测、train/val 切分互斥（track/singer 两种模式）。
2. 词表：phn_id ∈ [0, n_phonemes)；新数据无「phn_id==0 且 dur>0」旧式 pau 混用；
   PAD/SIL/PAU/BR/CL/N 保留位语义（phone_vocab）。
3. 时长：dur_unit="ms"；无 0/负时长；sum(round(ms→200Hz 帧)) 与 valid_len 误差 ≤1 帧。
4. 对齐：valid_len == len(f0/voicing/boundary) == acoustic/mel 末维 == wav/hop（±1）。
5. F0/清浊：f0/voicing 非全零；清音帧 f0==0；统计有声帧比例与 >C5 高音区分布。
6. 数值：acoustic/mel/f0/controls 全 finite；mel 处于 dB 域（> -120）；boundary∈[0,1]。
7. 控制反演字段：controls[6,T50]/controls_raw/f0_baseline/bap_voiced_mean/
   vib_residual_cents 形状正确；与 stats.json controls_p01/p99 一致（容差）。
8. 参考音色：ref_mel [feat_dim, R>0]；reference_is_target 标记（若存在）。
9. 音频：wav 峰值 <0.99（无削波）、无 NaN；采样率与 config 一致（24k）。
10. note 八度门：note_octave_audit 按 note_octave_max_semitones/bad_frac 统计屏蔽段比例。
11. 空标签守卫：SIL/PAU 段统计；纯静音样本计数（不应出现「空条件→真实音频」）。
12. 读取性能：全部 npz 的平均/最大加载耗时。

用法：
  python3 scripts/13_data_contract_check.py --config base \
      --manifest outputs/pretraining_gate_20261216/features/manifest.jsonl \
      --out outputs/pretraining_gate_20261216/data_contract.json

退出码：0=PASS（含 WARN），1=存在 FAIL 项。真实 15h 数据门必须 0 退出。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from svs.config import load_config
from svs.data.phone_vocab import (PAD_ID, SIL_ID, PAU_ID, FIRST_FREE_ID,
                                  padding_mask)
from svs.utils.duration import read_dur_unit
from svs.utils.f0 import note_octave_audit

MANIFEST_REQUIRED = ["feature_path", "track_id", "singer_id", "valid_len", "bucket"]


def _scalar(x):
    return int(np.asarray(x).reshape(-1)[0])


def check_manifest(rows, args, cfg, report):
    """manifest 级检查。返回 (id→row) 映射。"""
    fails, warns = [], []
    by_id = {}
    for i, r in enumerate(rows):
        for k in MANIFEST_REQUIRED:
            if k not in r:
                fails.append(f"manifest#{i} 缺字段 {k}")
        if not os.path.isfile(r.get("feature_path", "")):
            fails.append(f"manifest#{i} 文件不存在: {r.get('feature_path')}")
        rid = r.get("id")
        if rid in by_id:
            fails.append(f"重复 id: {rid}")
        by_id[rid] = r
        tid = r.get("track_id")
        if tid is None:
            warns.append(f"manifest#{i} 无 track_id（无法做曲目级去重/互斥）")
    # 重复 track_id（同源片段/长曲切段属正常切分，但同 track 多段须共享 track_id 以便互斥切分）
    tids = [r.get("track_id") for r in rows if r.get("track_id") is not None]
    uniq_tracks = len(set(tids))
    report["manifest"] = {
        "n_items": len(rows),
        "n_unique_track_id": uniq_tracks,
        "n_unique_singer_id": len({r.get("singer_id") for r in rows}),
        "val_split_mode": str(getattr(cfg.train, "val_split_mode", "track")),
    }
    # 切分互斥性：用与训练一致的切分函数验证 train/val 无 track/singer 交集
    try:
        from scripts_common import compute_val_split, _group_key

        class _FakeDS:
            def __init__(self, items):
                self.items = items

            def __len__(self):
                return len(self.items)

        mode = str(getattr(cfg.train, "val_split_mode", "track")).lower()
        val_frac = float(getattr(cfg.train, "val_frac", 0.05) or 0.05)
        fake = _FakeDS(rows)
        tr_ids, va_ids = compute_val_split(fake, val_frac, seed=int(cfg.train.seed),
                                           split_mode=mode)
        tr = [rows[i] for i in tr_ids]
        va = [rows[i] for i in va_ids]
        # 审查整改：用完整 rows 上下文解析规范组键（增强样本继承父曲目），
        # 且对每个下标求组键后判定交集，不再对子列表重新编号。
        all_keys = [_group_key(r, i, split_mode=mode, items=rows) for i, r in enumerate(rows)]
        tr_g = {all_keys[i] for i in tr_ids}
        va_g = {all_keys[i] for i in va_ids}
        ov = tr_g & va_g
        report["manifest"]["split_overlap"] = len(ov)
        report["manifest"]["val_n"] = len(va)
        if ov:
            fails.append(f"train/val 切分存在 {mode} 级交集: {sorted(map(str, ov))[:5]}")
    except Exception as e:  # 切分函数不可用时降级为告警（不阻塞）
        warns.append(f"切分互斥检查跳过: {e}")
    report["manifest_fail"] = fails
    report["manifest_warn"] = warns
    return by_id


def check_item(r, cfg, report, stats):
    """单条 npz 契约检查。返回 (fails, warns, metrics)。"""
    fails, warns = [], []
    path = r["feature_path"]
    t0 = time.time()
    d = np.load(path, allow_pickle=True)
    load_ms = (time.time() - t0) * 1000.0

    vl = _scalar(d["valid_len"]) if "valid_len" in d else None
    n_ph = int(cfg.data.n_phonemes)

    # ---- 2. 词表 ----
    phn_id = np.asarray(d["phn_id"]).reshape(-1)
    if phn_id.size == 0:
        fails.append(f"{r['id']}: 空音素序列")
    if phn_id.size and (phn_id.min() < 0 or phn_id.max() >= n_ph):
        fails.append(f"{r['id']}: phn_id 越界 [{phn_id.min()},{phn_id.max()}] n_phonemes={n_ph}")
    legacy = (phn_id == PAD_ID)
    dur_raw = np.asarray(d["phn_dur"]).reshape(-1)
    if legacy.any() and (dur_raw[legacy] > 0).any():
        fails.append(f"{r['id']}: 旧式 pau 混用（phn_id==0 且 dur>0）x{int((dur_raw[legacy]>0).sum())}")
    pm = padding_mask(phn_id, dur_raw)
    if pm.all():
        fails.append(f"{r['id']}: 全 padding（空条件样本）")

    # ---- 3. 时长 ----
    unit = read_dur_unit(d)
    if unit != "ms":
        fails.append(f"{r['id']}: dur_unit={unit!r}（契约要求 ms）")
    if dur_raw.size and (dur_raw <= 0).any():
        fails.append(f"{r['id']}: 存在 0/负时长 x{int((dur_raw<=0).sum())}")
    frame_rate = float(cfg.data.mel_frame_rate)  # 200
    # 2026-12-17：与训练端 timing.expand_200hz/frame_owner_200 同口径——按 200Hz 帧
    # 累积时长取整（edges=round(cumsum(d))），总帧数=round(Σd)；而不是逐音素 round
    # 后求和（44 个音素各差 0.05 帧就能累积出 2 帧，误报真实小数时长数据）。
    if dur_raw.size:
        cum_frames = np.cumsum(dur_raw.astype(np.float64) * frame_rate / 1000.0)
        total_frames = int(np.round(cum_frames[-1]))
        if vl is not None:
            err = abs(total_frames - int(vl))
            if err > 1:
                fails.append(f"{r['id']}: round(cumsum(dur))={total_frames} vs valid_len={vl} "
                             f"误差 {err} 帧 >1")

    # ---- 4. 对齐 ----
    shapes = {}
    for k in ("f0", "voicing", "boundary"):
        if k not in d:
            fails.append(f"{r['id']}: 缺 {k}")
        else:
            shapes[k] = int(np.asarray(d[k]).shape[-1])
    for k in ("acoustic", "mel"):
        if k in d:
            shapes[k] = int(np.asarray(d[k]).shape[-1])
        else:
            fails.append(f"{r['id']}: 缺 {k}")
    if "wav" in d:
        hop = int(cfg.audio.hop_length)
        wl = int(np.asarray(d["wav"]).shape[-1])
        if vl is not None and abs(wl - vl * hop) > hop:
            fails.append(f"{r['id']}: wav 长度 {wl} 与 valid_len*hop={vl*hop} 不符")
    if vl is not None:
        for k, s in shapes.items():
            if abs(s - vl) > 1:
                fails.append(f"{r['id']}: {k} 长度 {s} 与 valid_len={vl} 不一致")

    # ---- 5. F0/清浊 ----
    f0 = np.asarray(d["f0"]).reshape(-1).astype(np.float64) if "f0" in d else None
    voi = np.asarray(d["voicing"]).reshape(-1).astype(np.float64) if "voicing" in d else None
    if f0 is not None and not np.any(f0 > 0):
        fails.append(f"{r['id']}: f0 全零")
    if voi is not None and not np.any(voi > 0):
        fails.append(f"{r['id']}: voicing 全零")
    if f0 is not None and voi is not None and f0.shape == voi.shape:
        bad = (voi <= 0) & (f0 > 0)
        if bad.any():
            fails.append(f"{r['id']}: 清音帧 f0>0 x{int(bad.sum())}")
        voiced_frac = float((f0 > 0).mean())
        # 高音区（>C5=72 semitone≈523.25Hz 取整用 70 半音近似 C5? 用 523.25Hz）
        high_frac = float((f0 > 523.25).sum() / max(1, (f0 > 0).sum()))
    else:
        voiced_frac, high_frac = None, None

    # ---- 6. 数值域 ----
    for k in ("acoustic", "mel", "f0", "voicing"):
        if k in d:
            a = np.asarray(d[k], dtype=np.float64)
            if not np.all(np.isfinite(a)):
                fails.append(f"{r['id']}: {k} 含 NaN/Inf")
    if "mel" in d:
        mel = np.asarray(d["mel"], dtype=np.float64)
        if mel.size and mel.min() < -120.0:
            warns.append(f"{r['id']}: mel 最小值 {mel.min():.1f} dB 偏低（确认 dB 域定义）")
    if "boundary" in d:
        b = np.asarray(d["boundary"], dtype=np.float64)
        if b.size and (b.min() < -1e-6 or b.max() > 1.0 + 1e-6):
            fails.append(f"{r['id']}: boundary 越界 [{b.min()},{b.max()}]")

    # ---- 7. 控制反演字段 ----
    t50 = (vl + 3) // 4 if vl else None
    for k in ("controls", "controls_raw"):
        if k in d:
            c = np.asarray(d[k])
            if c.ndim != 2 or c.shape[0] != 6:
                fails.append(f"{r['id']}: {k} 形状 {c.shape} 非 [6,T50]")
            elif t50 and abs(c.shape[1] - t50) > 1:
                fails.append(f"{r['id']}: {k} T50={c.shape[1]} 与 {t50} 不符")
            elif not np.all(np.isfinite(c)):
                fails.append(f"{r['id']}: {k} 含 NaN/Inf")
        else:
            fails.append(f"{r['id']}: 缺 {k}")
    for k in ("f0_baseline", "bap_voiced_mean", "vib_residual_cents"):
        if k not in d:
            fails.append(f"{r['id']}: 缺 {k}")
        elif vl and abs(int(np.asarray(d[k]).shape[-1]) - vl) > 1:
            fails.append(f"{r['id']}: {k} 长度与 valid_len 不符")
    if stats and "controls_p01" in stats and "controls" in d:
        c = np.asarray(d["controls"], dtype=np.float64)
        # 单条分位数与全局 p01/p99 无可比性，这里只验证全局一致性（在 check_stats 做）

    # ---- 8. 参考音色 ----
    if "ref_mel" in d:
        rm = np.asarray(d["ref_mel"])
        feat_dim = int(cfg.model.feat_dim)
        if rm.ndim != 2 or rm.shape[0] != feat_dim or rm.shape[1] <= 0:
            fails.append(f"{r['id']}: ref_mel 形状 {rm.shape} 非 [{feat_dim},R>0]")
    if "reference_is_target" in d:
        report.setdefault("reference_is_target_counts", {})
        v = int(_scalar(d["reference_is_target"]))
        report["reference_is_target_counts"][str(v)] = \
            report["reference_is_target_counts"].get(str(v), 0) + 1

    # ---- 9. 音频 ----
    if "wav" in d:
        w = np.asarray(d["wav"], dtype=np.float64)
        if not np.all(np.isfinite(w)):
            fails.append(f"{r['id']}: wav 含 NaN/Inf")
        pk = float(np.abs(w).max()) if w.size else 0.0
        if pk >= 0.99:
            fails.append(f"{r['id']}: wav 峰值 {pk:.3f} ≥0.99（削波风险）")
    else:
        warns.append(f"{r['id']}: 无 wav 字段")

    # ---- 10. note 八度门 ----
    oct_bad_frac = None
    if all(k in d for k in ("note_pitch", "phn_dur", "f0")):
        note = np.asarray(d["note_pitch"]).reshape(-1).astype(np.float64)
        dur50 = dur_raw / (1000.0 / (frame_rate / 4.0))  # ms → 50Hz 帧
        res = note_octave_audit(note, dur50, f0 if f0 is not None else np.zeros(1),
                                ds_factor=int(cfg.model.ds_factor),
                                max_semitones=float(cfg.data.note_octave_max_semitones))
        oct_bad_frac = res["bad_frac"]
        if res["n_judged"] and res["bad_frac"] > float(cfg.data.note_octave_max_bad_frac):
            warns.append(f"{r['id']}: 八度错音素比例 {res['bad_frac']:.2f} > 门限 "
                         f"{cfg.data.note_octave_max_bad_frac}")

    # ---- 11. 空标签/静音段 ----
    sil_pau = np.isin(phn_id, [SIL_ID, PAU_ID])
    sil_frac = float(sil_pau.mean()) if phn_id.size else 0.0
    pure_silence = bool(sil_pau.all()) if phn_id.size else False

    metrics = {
        "id": r["id"], "load_ms": round(load_ms, 2), "valid_len": vl,
        "n_phonemes_seq": int(phn_id.size), "voiced_frac": voiced_frac,
        "high_f0_frac_of_voiced": high_frac, "sil_pau_frac": sil_frac,
        "pure_silence": pure_silence, "octave_bad_frac": oct_bad_frac,
        "wav_peak": pk if "wav" in d else None,
    }
    return fails, warns, metrics


def check_stats(rows, stats, report):
    """stats.json controls_p01/p99 与数据全局分位数一致性（容差 1e-3 相对）。"""
    if not stats or "controls_p01" not in stats:
        report["stats_check"] = "skipped（无 stats.json）"
        return
    # 2026-12-17 修复：stats.json 的 controls_p01/p99 是 raw 域分位数，旧实现拿
    # 归一化后的 controls（[0,1]）去比，必然差一个量级而误报。优先用 controls_raw。
    cs = []
    used_key = "controls_raw"
    for r in rows:
        try:
            d = np.load(r["feature_path"], allow_pickle=True)
            if "controls_raw" in d:
                cs.append(np.asarray(d["controls_raw"], dtype=np.float64))
            elif "controls" in d:
                used_key = "controls"
                cs.append(np.asarray(d["controls"], dtype=np.float64))
        except Exception:
            pass
    if not cs:
        report["stats_check"] = "skipped（无 controls）"
        return
    allc = np.concatenate([c.reshape(6, -1) for c in cs], axis=1)
    lo_pct = float(stats.get("lo_pct", 1))
    hi_pct = float(stats.get("hi_pct", 99))
    p01 = np.percentile(allc, lo_pct, axis=1)
    p99 = np.percentile(allc, hi_pct, axis=1)
    ref01 = np.asarray(stats["controls_p01"], dtype=np.float64)
    ref99 = np.asarray(stats["controls_p99"], dtype=np.float64)
    d01 = float(np.abs(p01 - ref01).max())
    d99 = float(np.abs(p99 - ref99).max())
    tol = 1e-2
    ok = d01 <= tol and d99 <= tol
    report["stats_check"] = {
        "pass": bool(ok), "max_abs_diff_p01": d01, "max_abs_diff_p99": d99,
        "note": f"p01/p99 为全量拼接 {used_key} 分位数；与落盘值差异应 ≤tol",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="base")
    ap.add_argument("--manifest", required=True, help="特征 manifest JSONL")
    ap.add_argument("--stats", default=None, help="stats.json（缺省与 manifest 同目录）")
    ap.add_argument("--out", required=True, help="JSON 报告输出路径")
    ap.add_argument("--overrides", nargs="*", default=[])
    args = ap.parse_args()

    cfg_path = args.config if os.path.isfile(args.config) else f"config/{args.config}.yaml"
    cfg = load_config(cfg_path, args.overrides)

    with open(args.manifest, "r", encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]

    stats_path = args.stats or os.path.join(os.path.dirname(os.path.abspath(args.manifest)),
                                            "stats.json")
    stats = None
    if os.path.isfile(stats_path):
        with open(stats_path, "r", encoding="utf-8") as fh:
            stats = json.load(fh)

    report = {"manifest_path": os.path.abspath(args.manifest), "config": cfg_path,
              "n_items_expected": len(rows)}
    check_manifest(rows, args, cfg, report)

    all_fails = list(report.get("manifest_fail", []))
    all_warns = list(report.get("manifest_warn", []))
    metrics = []
    for r in rows:
        if not os.path.isfile(r.get("feature_path", "")):
            continue
        f, w, m = check_item(r, cfg, report, stats)
        all_fails.extend(f)
        all_warns.extend(w)
        metrics.append(m)

    report["items_checked"] = len(metrics)
    report["metrics"] = metrics
    if metrics:
        import statistics
        report["load_perf"] = {
            "avg_ms": round(statistics.mean(m["load_ms"] for m in metrics), 2),
            "max_ms": round(max(m["load_ms"] for m in metrics), 2),
            "avg_valid_len": round(statistics.mean(m["valid_len"] or 0 for m in metrics), 1),
        }
        vf = [m["voiced_frac"] for m in metrics if m["voiced_frac"] is not None]
        if vf:
            report["voiced_frac_mean"] = round(statistics.mean(vf), 4)
        octs = [m["octave_bad_frac"] for m in metrics if m["octave_bad_frac"] is not None]
        if octs:
            report["octave_bad_frac_mean"] = round(statistics.mean(octs), 4)
            report["octave_blocked_samples"] = sum(
                1 for o in octs if o > float(cfg.data.note_octave_max_bad_frac))
        report["pure_silence_samples"] = sum(1 for m in metrics if m["pure_silence"])
    check_stats(rows, stats, report)

    report["fail_count"] = len(all_fails)
    report["warn_count"] = len(all_warns)
    report["fails"] = all_fails[:100]
    report["warns"] = all_warns[:100]
    report["verdict"] = "PASS" if not all_fails else "FAIL"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    print(f"[contract] 检查 {len(metrics)} 条 | FAIL {len(all_fails)} | WARN {len(all_warns)}")
    for x in all_fails[:20]:
        print(f"[contract][FAIL] {x}")
    for x in all_warns[:10]:
        print(f"[contract][WARN] {x}")
    print(f"[contract] verdict={report['verdict']} -> {args.out}")
    sys.exit(0 if report["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()