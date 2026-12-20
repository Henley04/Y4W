#!/usr/bin/env python3
"""16 进程并行合并分片特征（语义与 finalize_merge.py 逐行等价，幂等）。

输入：/work1/share/henley979/svs-data/feat_parts/part_XX/{manifest.jsonl, npz/}
输出：/work1/share/henley979/svs-data/feat15h/{npz/sXX_*.npz, manifest.jsonl, stats.json}
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

WORK = "/work1/share/henley979/svs-data/feat_parts"
FEAT = "/work1/share/henley979/svs-data/feat15h"
NPZ_OUT = os.path.join(FEAT, "npz")
NS = int(os.environ.get("NSHARDS", "16"))
NPROC = int(os.environ.get("NPROC", "16"))

sys.path.insert(0, "/public/home/henley/nonauto-svs-code")
from svs.config import load_config, resolve_config_path              # noqa: E402
from svs.data.control_inversion import (                            # noqa: E402
    apply_control_normalizer, fit_control_normalizer)


def _load_ctrl(arg):
    """arg = (src_part_npz, None)；返回 (controls_raw, valid_len 原始值)。"""
    src = arg[0] if isinstance(arg, tuple) else arg
    with np.load(src, allow_pickle=False) as z:
        if "controls_raw" in z.files:
            return (np.asarray(z["controls_raw"], dtype=np.float64), int(z["valid_len"]))
    return None


def _rewrite(arg):
    src, dst, ctrl_norm = arg
    with np.load(src, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if "controls_raw" in d:
        d["controls"] = apply_control_normalizer(d["controls_raw"], ctrl_norm)
    tmp = dst + ".tmp.npz"
    np.savez_compressed(tmp, **d)
    os.replace(tmp, dst)
    return 1


def _acc(a):
    """与 01/merge 的统计口径一致：a.T.reshape(-1, a.shape[0]) 后按列求和。"""
    x = np.asarray(a, dtype=np.float64)
    b = x.T.reshape(-1, x.shape[0])
    return b.sum(0), (b * b).sum(0), int(b.shape[0])


def _stat(fp):
    out = {"ms": None, "bs": None, "as": None, "n": 0}
    with np.load(fp, allow_pickle=False) as z:
        keys = set(z.files)
        if "mcep" in keys and "bap" in keys:
            out["ms"] = _acc(z["mcep"])
            out["bs"] = _acc(z["bap"])
            out["n"] = 1
        if "acoustic" in keys:
            out["as"] = _acc(z["acoustic"])
    return out


def main():
    cfg = load_config(resolve_config_path("15h"), [])
    ds_factor = int(cfg.model.ds_factor)
    os.makedirs(NPZ_OUT, exist_ok=True)

    # ---- 1) items 清单（顺序：shard 0..NS-1，分片内保持 manifest 顺序）----
    items = []
    pairs = []          # (src_part_npz, dst_final_npz)
    ctrl_args = []
    for k in range(NS):
        mp = os.path.join(WORK, "part_%02d" % k, "manifest.jsonl")
        if not os.path.exists(mp):
            print("[pmerge][WARN] missing shard manifest:", mp, flush=True)
            continue
        for line in open(mp, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            it = json.loads(line)
            src = it["feature_path"]
            if not os.path.exists(src):
                print("[pmerge][WARN] missing part npz:", src, flush=True)
                continue
            dst = os.path.join(NPZ_OUT, "s%02d_" % k + os.path.basename(src))
            it["feature_path"] = dst
            it["id"] = "s%02d_" % k + str(it["id"])
            items.append(it)
            pairs.append((src, dst))
            ctrl_args.append((src, None))
    print("[pmerge] items=%d" % len(items), flush=True)
    assert items, "no shard output"

    # ---- 2) 全局 control 归一化（并行读 controls_raw/valid_len）----
    t0 = time.time()
    with Pool(NPROC) as pool:
        res = pool.map(_load_ctrl, ctrl_args, chunksize=32)
    raw_curves, valid_lens = [], []
    for r in res:
        if r is not None:
            raw_curves.append(r[0]); valid_lens.append(int(r[1]) // ds_factor)
    ctrl_norm = fit_control_normalizer(raw_curves, valid_lens=valid_lens)
    print("[pmerge] ctrl_norm fitted (%d curves): p01=%s p99=%s (%.1fs)" % (
        len(raw_curves), [round(v, 3) for v in ctrl_norm["controls_p01"]],
        [round(v, 3) for v in ctrl_norm["controls_p99"]], time.time() - t0), flush=True)
    del raw_curves, valid_lens, res

    # ---- 3) 并行写出 final npz（含归一化 controls；覆盖式，幂等）----
    t0 = time.time()
    tasks = [(src, dst, ctrl_norm) for src, dst in pairs]
    with Pool(NPROC) as pool:
        n = 0
        for _ in pool.imap_unordered(_rewrite, tasks, chunksize=32):
            n += 1
    print("[pmerge] rewritten npz=%d (%.1fs)" % (n, time.time() - t0), flush=True)

    # ---- 4) 并行统计（mcep/bap/acoustic，按帧求和/平方和）----
    t0 = time.time()
    fps = [dst for _, dst in pairs]
    with Pool(NPROC) as pool:
        stats_list = pool.map(_stat, fps, chunksize=64)
    m_sum = m_sq = b_sum = b_sq = a_sum = a_sq = None
    m_n = b_n = a_n = 0
    n_items = 0
    for s in stats_list:
        if s["ms"] is not None:
            sm, sqm, cn = s["ms"]
            m_sum = sm if m_sum is None else m_sum + sm
            m_sq = sqm if m_sq is None else m_sq + sqm
            m_n += cn
            sb, sqb, cnb = s["bs"]
            b_sum = sb if b_sum is None else b_sum + sb
            b_sq = sqb if b_sq is None else b_sq + sqb
            b_n += cnb
            n_items += s["n"]
        if s["as"] is not None:
            sa, sqa, cna = s["as"]
            a_sum = sa if a_sum is None else a_sum + sa
            a_sq = sqa if a_sq is None else a_sq + sqa
            a_n += cna
    if a_n > 0:
        a_mean = a_sum / a_n
        a_var = np.maximum(a_sq / a_n - a_mean * a_mean, 0.0)
        acoustic_mean = a_mean.tolist()
        acoustic_std = np.sqrt(a_var).clip(1e-3).tolist()
    else:
        acoustic_mean, acoustic_std = -50.0, 13.0
    if n_items > 0:
        m_mean = m_sum / m_n
        m_var = np.maximum(m_sq / m_n - m_mean * m_mean, 0.0)
        mcep_mean = m_mean.tolist()
        mcep_std = np.sqrt(m_var).clip(1e-3).tolist()
        if b_n > 0:
            b_mean = b_sum / b_n
            b_var = np.maximum(b_sq / b_n - b_mean * b_mean, 0.0)
            bap_mean = b_mean.tolist()
            bap_std = np.sqrt(b_var).clip(1e-3).tolist()
        else:
            bap_mean, bap_std = [], []
        stats = {
            "mcep_mean": mcep_mean, "mcep_std": mcep_std,
            "bap_mean": bap_mean, "bap_std": bap_std,
            "acoustic_mean": acoustic_mean, "acoustic_std": acoustic_std,
            "num_items": n_items,
            "note": "target-domain stats; mcep/bap audit only; acoustic=80-dim log-mel(dB)",
        }
    else:
        stats = {"mcep_mean": 0.0, "mcep_std": 1.0, "bap_mean": 0.0, "bap_std": 1.0,
                 "acoustic_mean": acoustic_mean, "acoustic_std": acoustic_std, "num_items": 0}
    stats.update(ctrl_norm)
    with open(os.path.join(FEAT, "stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    with open(os.path.join(FEAT, "manifest.jsonl"), "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    hours = sum(float(it.get("seg_duration_hours") or 0.0) for it in items)
    print("[pmerge] stats done (%.1fs) items=%d hours=%.2f npz=%d" % (
        time.time() - t0, len(items), hours, len(os.listdir(NPZ_OUT))), flush=True)
    print("PMERGE_DONE", flush=True)


if __name__ == "__main__":
    main()
