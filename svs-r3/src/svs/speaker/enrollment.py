"""多参考注册（enrollment）与训练期参考 embedding 选择（方案 §9–§11、§22）。

* ``enroll_reference_waveform/file``：参考波形 → 4 s 候选窗（2 s 步幅、按能量选不重叠窗）
  → 每窗编码 192 维 → 鲁棒质量加权聚合（n>=3 时 MAD 剔除离群参考）→ L2 归一化；
* ``select_reference_embedding``：训练样本按「同歌手、不同规范曲目、非目标自身/增广兄弟」
  从缓存参考池按 1/2/3/4/5 段概率抽 k 个片段并聚合；无合法参考直接抛
  ``NO_CROSS_TRACK_REFERENCE``，绝不回退目标自身。
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from svs.data.reference import track_keys, tracks_overlap

_DEFAULT_ENROLL = {
    "min_input_sec": 1.0,
    "min_normal_sec": 3.0,
    "target_chunk_sec": 4.0,
    "minimum_chunk_sec": 2.0,
    "candidate_stride_sec": 2.0,
    "max_selected_chunks": 5,
    "preferred_total_sec": 20.0,
    "allow_overlap_selected": False,
}
_DEFAULT_COUNT_PROB = {1: 0.40, 2: 0.30, 3: 0.20, 4: 0.05, 5: 0.05}


def _enroll_params(enrollment) -> dict:
    out = dict(_DEFAULT_ENROLL)
    if enrollment is not None:
        try:
            out.update({k: v for k, v in dict(enrollment).items() if v is not None})
        except Exception:
            pass
    return out


def aggregate_embeddings(embeddings, quality=None):
    """多参考 embedding 聚合（方案 §11）：L2 归一化 → 一致性离群剔除 → 质量加权平均 → L2。

    embeddings: [K,192] tensor/array；quality: 可选 [K] 权重（clamp 到 [0.1,1.0]）。
    返回 (unit_embedding [192], info{dict})。
    """
    e = torch.as_tensor(embeddings, dtype=torch.float32)
    if e.ndim == 1:
        e = e.unsqueeze(0)
    if e.ndim != 2 or e.shape[1] != 192:
        raise ValueError(f"[enrollment] 期望 [K,192]，实际 {tuple(e.shape)}")
    if e.shape[0] == 0:
        raise ValueError("[enrollment] 没有可用参考 embedding")
    if not torch.isfinite(e).all():
        raise ValueError("[enrollment] embedding 含 NaN/Inf")
    if bool((e.norm(dim=-1) < 1e-6).any()):
        raise ValueError("[enrollment] 存在零范数 embedding")
    e = F.normalize(e, p=2, dim=-1, eps=1e-8)
    n = e.shape[0]

    if quality is None:
        q = torch.ones(n, dtype=torch.float32)
    else:
        q = torch.as_tensor(quality, dtype=torch.float32).reshape(-1)
        if q.shape[0] != n:
            raise ValueError(f"[enrollment] quality 长度 {q.shape[0]} != 参考数 {n}")
        if not torch.isfinite(q).all():
            raise ValueError("[enrollment] quality 含 NaN/Inf")
        q = q.clamp(0.1, 1.0)

    keep = torch.ones(n, dtype=torch.bool)
    if n >= 3:
        sim = e @ e.T
        consistency = (sim.sum(dim=1) - 1.0) / (n - 1)
        median = consistency.median()
        mad = (consistency - median).abs().median()
        threshold = median - torch.maximum(3.0 * mad, torch.tensor(0.08, dtype=torch.float32))
        keep = consistency >= threshold
    if not bool(keep.any()):
        raise RuntimeError("[enrollment] 所有参考被判为离群（身份不一致）")

    weights = q * keep.to(q.dtype)
    weights = weights / weights.sum().clamp_min(1e-8)
    result = (weights[:, None] * e).sum(dim=0)
    if float(result.norm()) < 1e-6:
        raise RuntimeError("[enrollment] 聚合结果坍缩")
    return F.normalize(result, dim=0, eps=1e-8), {
        "kept": int(keep.sum()),
        "total": int(n),
        "weights": weights.tolist(),
        "consistency": ((e @ e.T).sum(dim=1) - 1.0).div(max(1, n - 1)).tolist() if n > 1 else [1.0],
    }


def select_reference_chunks(wav16, enrollment=None) -> list[tuple[int, int]]:
    """从 16 kHz 参考波形挑选不重叠候选窗（采样点区间 [(start,end),...]）。"""
    p = _enroll_params(enrollment)
    if not torch.is_tensor(wav16):
        wav16 = torch.as_tensor(wav16)
    wav16 = wav16.detach().float().reshape(-1)
    if not torch.isfinite(wav16).all():
        raise ValueError("[enrollment] 参考波形含 NaN/Inf")
    sr = 16000
    n = int(wav16.numel())
    dur = n / sr
    if dur < float(p["min_input_sec"]):
        raise ValueError(f"[enrollment] 参考时长短于 {p['min_input_sec']}s（{dur:.3f}s）")
    target = max(1, int(round(float(p["target_chunk_sec"]) * sr)))
    stride = max(1, int(round(float(p["candidate_stride_sec"]) * sr)))
    max_chunks = max(1, int(p["max_selected_chunks"]))
    allow_overlap = bool(p["allow_overlap_selected"])

    if n <= target:
        return [(0, n)]
    starts = list(range(0, max(1, n - target + 1), stride))
    cands = []
    for s in starts:
        seg = wav16[s:s + target]
        if seg.numel() < target:
            continue
        rms = float(seg.square().mean().sqrt().item())
        cands.append((rms, s, s + target))
    if not cands:
        return [(0, min(n, target))]
    best_rms = max(c[0] for c in cands)
    if best_rms < 1e-5:
        raise ValueError("[enrollment] 参考波形近似静音")
    cands = [c for c in cands if c[0] >= max(1e-5, 0.05 * best_rms)]
    cands.sort(key=lambda c: (-c[0], c[1]))
    chosen: list[tuple[int, int]] = []
    for rms, s, e in cands:
        if len(chosen) >= max_chunks:
            break
        if not allow_overlap and any(not (e <= cs or s >= ce) for cs, ce in chosen):
            continue
        chosen.append((s, e))
    chosen.sort(key=lambda x: x[0])
    return chosen


def enroll_reference_waveform(wav16, encoder, enrollment=None) -> dict:
    """参考波形（16 kHz 单声道）→ {embedding[192], chunks, num_chunks, agg_info}。"""
    if not torch.is_tensor(wav16):
        wav16 = torch.as_tensor(wav16)
    wav16 = wav16.detach().float().reshape(-1).cpu()
    spans = select_reference_chunks(wav16, enrollment)
    embs = [encoder.encode_16k(wav16[s:e]).reshape(-1).cpu() for s, e in spans]
    stacked = torch.stack(embs, dim=0)
    raw, info = aggregate_embeddings(stacked)
    return {
        "embedding": raw,
        "chunks": [(s / 16000.0, e / 16000.0) for s, e in spans],
        "num_chunks": len(spans),
        "agg_info": info,
    }


def enroll_reference_file(path: str, encoder, enrollment=None, channel: int = 0) -> dict:
    """参考音频文件（任意受支持采样率）→ 16 kHz → enrollment。"""
    from .frontend import load_reference_16k

    wav16 = load_reference_16k(path, channel=channel)
    return enroll_reference_waveform(wav16, encoder, enrollment)


def _singer_key(item) -> str:
    if not isinstance(item, dict):
        return ""
    v = item.get("singer_id", item.get("spk_id", ""))
    return "" if v in (None, "") else str(v)


def _parse_count_probs(policy) -> tuple[list[int], np.ndarray]:
    raw = None
    if policy is not None:
        try:
            raw = policy.get("reference_count_prob", None)
        except AttributeError:
            raw = None
    if not raw:
        raw = _DEFAULT_COUNT_PROB
    pairs = sorted((int(k), float(v)) for k, v in dict(raw).items() if float(v) > 0)
    if not pairs:
        raise ValueError("[enrollment] reference_count_prob 没有正概率项")
    ks = [k for k, _ in pairs]
    ps = np.asarray([v for _, v in pairs], dtype=np.float64)
    ps = ps / ps.sum()
    return ks, ps


def select_reference_embedding(item, rows, embeddings, policy=None, seed: int = 0, idx: int = 0,
                               quality=None) -> dict:
    """训练期从缓存参考池选多参考并聚合（方案 §5/§11/§22），纯函数便于单测。

    item: 目标样本元数据（singer_id/spk_id、track 键字段）；
    rows: 缓存 index 行列表（每条含 singer_id、track 键、可选 audio_content_hash）；
    embeddings: [N,192] 与 rows 对齐的原始 embedding（行号按全局 row 经调用方映射）。
    """
    singer = _singer_key(item)
    if not singer:
        raise ValueError("[enrollment] 目标样本缺少 singer_id/spk_id")
    target_keys = track_keys(item, idx=idx)
    target_hash = str(item.get("audio_content_hash", "") or "").strip().lower()

    pool = []
    meta_by_row = {}
    for row_idx, meta in rows:
        row_idx = int(row_idx)
        meta_by_row[row_idx] = meta
        if _singer_key(meta) != singer:
            continue
        rk = track_keys(meta, idx=row_idx)
        if tracks_overlap(target_keys, rk):
            continue
        rh = str(meta.get("audio_content_hash", "") or "").strip().lower()
        if target_hash and rh and target_hash == rh:
            continue
        pool.append(row_idx)
    if not pool:
        raise RuntimeError(
            f"NO_CROSS_TRACK_REFERENCE: 目标 singer={singer} 无同歌手不同规范曲目的参考片段"
            f"（idx={idx}）；禁止回退目标自身，请补全参考池/缓存")

    ks, ps = _parse_count_probs(policy)
    rng = np.random.RandomState(((int(seed) * 1000003) + int(idx) * 9176 + 12345) & 0x7FFFFFFF)
    requested = int(rng.choice(ks, p=ps))
    k = min(requested, len(pool))

    order = rng.permutation(len(pool))
    selected, used_tracks = [], []
    # 第一遍尽量一轨一段，避免同曲相邻切片主导身份；不足再补同轨其余片段
    for j in order:
        if len(selected) >= k:
            break
        row = pool[int(j)]
        rk = track_keys(meta_by_row[row], idx=row)
        if any(tracks_overlap(rk, ut) for ut in used_tracks):
            continue
        selected.append(row)
        used_tracks.append(rk)
    if len(selected) < k:
        for j in order:
            if len(selected) >= k:
                break
            row = pool[int(j)]
            if row in selected:
                continue
            selected.append(row)

    e = np.asarray([embeddings[r] for r in selected], dtype=np.float32)
    q = None
    if quality is not None:
        q = [float(quality[r]) if quality[r] is not None else 1.0 for r in selected]
    raw, info = aggregate_embeddings(e, quality=q)
    return {
        "embedding": raw.numpy().astype(np.float32),
        "count": len(selected),
        "requested_count": requested,
        "row_indices": selected,
        "agg_info": info,
    }
