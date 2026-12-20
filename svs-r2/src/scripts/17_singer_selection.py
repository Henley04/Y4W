#!/usr/bin/env python3
"""Step 17：多歌手选样（TRAINING_PRE_TODO E2-03 / E1-13 音色数据准备）。

从 2–5 h 多歌手无标数据中用**冻结**音色编码器做 K-center（最远点）选样，
目标 100–200 名歌手，覆盖音区/性别/音色，生成可复现 manifest + 统计。

两种输入模式：
A. 预计算 embedding（推荐，编码器只需跑一次）：
   --embeddings emb.npz，含 emb[N,D]（L2 归一化）、singer_id[N]、
   可选 track_id[N]（字符串/整型）、duration_hours[N]。
B. 从特征 manifest 现提：--manifest <features/manifest.jsonl> + --spk-ckpt
   （冻结编码器；无 ckpt 须显式 --allow-random-spk，默认 FATAL 防随机音色入库）。

选样算法：按 singer_id 聚合质心（均值 + L2 归一化）→ K-center 最远点贪心：
初始取质心范数最接近 1 者，之后每步加入「与已选集合最小余弦距离最大」的歌手，
最大化音色覆盖。输出：
- 选中 manifest（JSONL：singer_id/track_id/duration_hours/选样序号）
- JSON 统计：选中歌手数、两两余弦 min/mean/max、近重复对（cos>0.99）、
  歌手间余弦分布、track 泄漏告警、每歌手时长/样本数。

用法（合成自测，无需真实数据）：
  python3 scripts/17_singer_selection.py --self-test --n-singers 20 --out <dir>
真实使用：
  python3 scripts/17_singer_selection.py --embeddings emb.npz --n-singers 150 --out <dir>
退出码：0=成功，1=失败或数据门未过（近重复/泄漏）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FAILS = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def l2norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def aggregate_per_singer(emb, singer_id):
    """按 singer_id 聚合质心（均值 + L2 归一化）。返回 (centroids[M,D], meta list)。"""
    groups = defaultdict(list)
    for i, s in enumerate(singer_id):
        groups[int(s)].append(i)
    ids, cents, meta = [], [], []
    for s in sorted(groups):
        idx = groups[s]
        c = l2norm(np.mean(emb[idx], axis=0, keepdims=True))[0]
        ids.append(s)
        cents.append(c)
        meta.append({"singer_id": s, "n_samples": len(idx)})
    return np.stack(cents), ids, meta


def kcenter_select(centroids, n_select, seed=0):
    """K-center 最远点贪心。返回选中在 centroids 中的下标列表。"""
    M = centroids.shape[0]
    n_select = min(n_select, M)
    # 初始：质心范数最接近 1（最「典型」）；此处质心已归一化，取第一个
    selected = [0]
    # 到已选集合的最小余弦距离（1 - cos）
    min_dist = 1.0 - centroids @ centroids[selected[0]]  # [M]
    for _ in range(n_select - 1):
        min_dist[selected] = -1.0  # 已选不再选
        nxt = int(np.argmax(min_dist))
        selected.append(nxt)
        min_dist = np.minimum(min_dist, 1.0 - centroids @ centroids[nxt])
    return selected


def pairwise_cosine(centroids, idx):
    C = centroids[idx]
    n = len(idx)
    sims = []
    for i in range(n):
        for j in range(i + 1, n):
            sims.append(float(C[i] @ C[j]))
    return np.array(sims) if sims else np.array([0.0])


def load_embeddings(args):
    z = np.load(args.embeddings, allow_pickle=True)
    emb = np.asarray(z["emb"], dtype=np.float32)
    sid = np.asarray(z["singer_id"]).reshape(-1)
    tid = np.asarray(z.get("track_id", np.arange(len(emb)).astype(str)), allow_pickle=True)
    dur = np.asarray(z.get("duration_hours", np.full(len(emb), 0.02)), dtype=np.float64)
    return emb, sid, tid, dur


def extract_from_manifest(args):
    """从特征 manifest 用冻结编码器现提 embedding。"""
    import torch
    from svs.config import load_config
    from svs.models.speaker_encoder import SelfSupervisedSpeakerEncoder
    cfg_path = args.config if os.path.isfile(args.config) else f"config/{args.config}.yaml"
    cfg = load_config(cfg_path, args.overrides)
    spk_mode = str(getattr(cfg.train, "spk_mode", "frozen")).lower()
    enc = SelfSupervisedSpeakerEncoder(cfg, int(cfg.audio.n_mels))
    if args.spk_ckpt:
        ck = torch.load(args.spk_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck) if isinstance(ck, dict) else ck
        enc.load_state_dict(sd, strict=False)
        print(f"[select] 冻结编码器已加载: {args.spk_ckpt}")
    elif spk_mode in ("frozen", "low_lr") and not args.allow_random_spk:
        raise SystemExit("[select][FATAL] spk_mode=frozen/low_lr 但无 --spk-ckpt；"
                         "随机音色编码器不得入库。确认接受随机音色请显式 --allow-random-spk")
    else:
        print("[select][WARN] 使用随机初始化编码器（仅选样流程验证，不代表可交付音色）")
    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    with open(args.manifest, "r", encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    emb, sid, tid, dur = [], [], [], []
    with torch.no_grad():
        for r in rows:
            d = np.load(r["feature_path"], allow_pickle=True)
            ref = np.asarray(d.get("ref_mel", d.get("mel")), dtype=np.float32)
            if ref.ndim == 2:  # [D, T] -> [1, D, T]
                ref = ref[None]
            e = enc(torch.from_numpy(ref))[0].numpy()
            emb.append(e)
            sid.append(int(r.get("singer_id", r.get("spk_id", 0))))
            tid.append(str(r.get("track_id", r.get("id", ""))))
            dur.append(float(r.get("seg_duration_hours", r.get("duration_hours", 0.02))))
    return (np.stack(emb).astype(np.float32), np.array(sid),
            np.array(tid), np.array(dur))


def _select_and_report(emb, sid, tid, dur, args, out_dir, source):
    os.makedirs(out_dir, exist_ok=True)
    cents, ids, meta = aggregate_per_singer(emb, sid)
    print(f"[select] 候选歌手 {len(ids)}，embedding dim={emb.shape[1]}")
    sel = kcenter_select(cents, args.n_singers, seed=args.seed)
    sel_ids = [ids[i] for i in sel]
    # 两两余弦
    sims = pairwise_cosine(cents, sel)
    near_dup = int((sims > 0.99).sum())
    # track 泄漏：同一 track_id 跨多个选中歌手
    track2singer = defaultdict(set)
    for i in sel:
        s = ids[i]
        for t, ss in zip(tid, sid):
            if int(ss) == s:
                track2singer[str(t)].add(s)
    leak = [t for t, ss in track2singer.items() if len(ss) > 1]
    # 选中歌手时长/样本覆盖
    sel_meta = []
    for rank, i in enumerate(sel):
        m = dict(meta[i])
        m["select_rank"] = rank
        m["centroid_norm"] = round(float(np.linalg.norm(cents[i])), 4)
        sel_meta.append(m)
    # 选中歌手总时长（显式累加，避免按 singer 索引的易错写法）
    sel_set = set(sel_ids)
    total_hours = float(sum(d for s, d in zip(sid, dur) if int(s) in sel_set))

    # 落盘 manifest
    man_path = os.path.join(out_dir, "selected_singers.jsonl")
    with open(man_path, "w", encoding="utf-8") as fh:
        for m in sel_meta:
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")
    stats = {
        "source": source,
        "n_candidates": len(ids), "n_selected": len(sel_ids),
        "selected_singer_ids": sel_ids,
        "pairwise_cosine": {"min": round(float(sims.min()), 4),
                            "mean": round(float(sims.mean()), 4),
                            "max": round(float(sims.max()), 4)},
        "near_duplicate_pairs_cos_gt_0.99": near_dup,
        "track_leakage_across_selected": len(leak),
        "selected_total_hours": round(total_hours, 4),
        "per_singer": sel_meta,
    }
    stats_path = os.path.join(out_dir, "selection_stats.json")
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)
    print(f"[select] 选中 {len(sel_ids)} 歌手 | 两两余弦 min/mean/max="
          f"{sims.min():.3f}/{sims.mean():.3f}/{sims.max():.3f} | 近重复对={near_dup} "
          f"| track泄漏={len(leak)} | 总时长={total_hours:.3f}h")
    print(f"[select] -> {man_path} ; {stats_path}")

    # 数据门
    check("E2-03.1 选中歌手数==目标（或候选上限）",
          len(sel_ids) == min(args.n_singers, len(ids)),
          f"{len(sel_ids)}/{min(args.n_singers, len(ids))}")
    check("E2-03.2 无重复歌手", len(set(sel_ids)) == len(sel_ids))
    check("E2-03.3 无近重复音色对（cos>0.99）", near_dup == 0, f"near_dup={near_dup}")
    check("E2-03.4 无跨歌手 track 泄漏", len(leak) == 0, f"leak={len(leak)}")
    # 覆盖度：选中歌手两两余弦应明显小于 1（分散）
    check("E2-03.5 音色分散（mean cos < 0.9）", float(sims.mean()) < 0.9,
          f"mean_cos={sims.mean():.3f}")
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true", help="合成 embedding 自测选样流程")
    ap.add_argument("--embeddings", default=None, help="预计算 embedding npz")
    ap.add_argument("--manifest", default=None, help="特征 manifest（现提模式）")
    ap.add_argument("--config", default="base")
    ap.add_argument("--spk-ckpt", default=None)
    ap.add_argument("--allow-random-spk", action="store_true")
    ap.add_argument("--n-singers", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overrides", nargs="*", default=[])
    args = ap.parse_args()

    if args.self_test:
        _select_and_report(*_self_test_data(args), args, args.out, source="self-test")
    elif args.embeddings:
        emb, sid, tid, dur = load_embeddings(args)
        _select_and_report(emb, sid, tid, dur, args, args.out, source=args.embeddings)
    elif args.manifest:
        emb, sid, tid, dur = extract_from_manifest(args)
        _select_and_report(emb, sid, tid, dur, args, args.out, source=args.manifest)
    else:
        raise SystemExit("需 --self-test / --embeddings / --manifest 之一")

    print(f"\n[select] {'ALL PASS' if not FAILS else 'FAIL: ' + ', '.join(FAILS)}")
    sys.exit(0 if not FAILS else 1)


def _self_test_data(args):
    rng = np.random.RandomState(args.seed)
    S = max(args.n_singers * 2, args.n_singers + 5)
    M, D = 4, 256
    base = l2norm(rng.randn(S, D))
    emb, sid, tid, dur = [], [], [], []
    for s in range(S):
        for m in range(M):
            emb.append(l2norm(base[s] + 0.05 * rng.randn(D)))
            sid.append(s); tid.append(f"track_s{s:03d}_m{m:02d}"); dur.append(0.02)
    return (np.stack(emb).astype(np.float32), np.array(sid),
            np.array(tid), np.array(dur))


if __name__ == "__main__":
    main()