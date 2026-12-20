"""身份 embedding 磁盘缓存（方案 §27 缓存与版本契约）。

目录布局::

    <cache_dir>/
        metadata.json      # schema_version/backend/revision/weight_sha256/frontend_version/...
        embeddings.npy     # [N,192] float32（每段 L2 归一化）
        index.jsonl        # 每行一条参考片段元数据（row 对应 embeddings 行号）
        quality.jsonl      # 每行对应 index 的质量字段（可为 UNKNOWN，不伪造检测值）

读取时按 ``expected_cache_metadata(cfg)`` 校验后端/权重 SHA256/前端版本/维度/dtype，
任一不匹配直接报错（不得静默复用旧缓存）。
"""
from __future__ import annotations

import json
import os

import numpy as np

from .config import (
    CACHE_SCHEMA_VERSION,
    FRONTEND_VERSION,
    ROUTE_PRETRAINED,
    resolve_repo_path,
    read_3dspeaker_commit,
    validate_speaker_config,
    verify_weight_file,
)

# 读取缓存时强制比对的元数据键（方案 §27）
REQUIRED_MATCH_KEYS = (
    "backend", "revision", "weight_sha256", "frontend_version",
    "embedding_dim", "sample_rate", "dtype", "normalization",
    "dither", "mean_normalization",
)


def expected_cache_metadata(cfg, require_weight_file: bool = True) -> dict:
    """由当前 speaker 配置与权重 lock 生成缓存期望元数据。"""
    spk = validate_speaker_config(cfg)
    if spk.route != ROUTE_PRETRAINED:
        raise ValueError("[speaker.cache] legacy 路线不使用外部身份缓存")
    info = verify_weight_file(cfg, require_file=require_weight_file)
    return {
        "backend": str(spk.backend),
        "model_id": str(spk.model.id),
        "revision": str(spk.model.revision),
        "weight_sha256": str(info.get("sha256") or ""),
        "source_commit": read_3dspeaker_commit(),
        "frontend_version": FRONTEND_VERSION,
        "embedding_dim": int(spk.model.embedding_size),
        "sample_rate": int(spk.frontend.sample_rate),
        "dtype": "float32",
        "normalization": "l2",
        "dither": float(spk.frontend.dither),
        "mean_normalization": bool(spk.frontend.mean_normalization),
    }


def build_cache_metadata(cfg, segment_sec: float = 4.0, extra: dict | None = None) -> dict:
    """生成写入 metadata.json 的完整元数据（含 schema_version）。"""
    meta = expected_cache_metadata(cfg, require_weight_file=True)
    meta.update({
        "schema_version": CACHE_SCHEMA_VERSION,
        "segment_sec": float(segment_sec),
    })
    if extra:
        meta.update(extra)
    return meta


def _read_jsonl(path: str) -> list[dict]:
    out = []
    if not os.path.isfile(path):
        return out
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _write_atomic(path: str, write_fn) -> None:
    tmp = path + ".tmp"
    write_fn(tmp)
    os.replace(tmp, path)


class SpeakerEmbeddingCache:
    """只读视图：metadata / index / quality / embeddings(memmap)。"""

    def __init__(self, cache_dir: str, metadata: dict, index: list[dict],
                 quality: list[dict], embeddings: np.ndarray):
        self.cache_dir = cache_dir
        self.metadata = metadata
        self.index = index
        self.quality = quality
        self.embeddings = embeddings
        self.dim = int(metadata.get("embedding_dim", 0))
        self.num_rows = int(embeddings.shape[0])

    @property
    def quality_scores(self):
        """按行提取 quality_score（缺失/UNKNOWN → None，聚合时按 1.0 计）。"""
        out = []
        for i in range(self.num_rows):
            q = self.quality[i] if i < len(self.quality) else {}
            v = q.get("quality_score") if isinstance(q, dict) else None
            out.append(float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None)
        return out

    def rows_with_meta(self):
        return [(i, self.index[i]) for i in range(self.num_rows)]

    @classmethod
    def load(cls, cache_dir: str, expected: dict | None = None, strict: bool = True):
        cache_dir = resolve_repo_path(cache_dir)
        if not cache_dir or not os.path.isdir(cache_dir):
            raise FileNotFoundError(f"[speaker.cache] 缓存目录不存在: {cache_dir}")
        meta_path = os.path.join(cache_dir, "metadata.json")
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(f"[speaker.cache] 缺少 metadata.json: {meta_path}")
        with open(meta_path, "r", encoding="utf-8") as fh:
            metadata = json.load(fh)
        if int(metadata.get("schema_version", 0)) != CACHE_SCHEMA_VERSION:
            raise RuntimeError(
                f"[speaker.cache] schema_version={metadata.get('schema_version')} "
                f"!= {CACHE_SCHEMA_VERSION}: {cache_dir}")
        if expected is not None:
            diffs = []
            for k in REQUIRED_MATCH_KEYS:
                ev = expected.get(k)
                if ev is None:
                    continue
                mv = metadata.get(k)
                if k == "dither":
                    ok = abs(float(mv) - float(ev)) < 1e-12
                elif k == "mean_normalization":
                    ok = bool(mv) == bool(ev)
                else:
                    ok = str(mv) == str(ev)
                if not ok:
                    diffs.append(f"{k}: cache={mv!r} expected={ev!r}")
            if diffs:
                msg = ("[speaker.cache] 缓存与当前身份后端指纹不匹配（需重建缓存）: "
                       + "; ".join(diffs) + f" @ {cache_dir}")
                if strict:
                    raise RuntimeError(msg)
                print("[speaker.cache][WARN] " + msg)

        index = _read_jsonl(os.path.join(cache_dir, "index.jsonl"))
        quality = _read_jsonl(os.path.join(cache_dir, "quality.jsonl"))
        emb_path = os.path.join(cache_dir, "embeddings.npy")
        if not os.path.isfile(emb_path):
            raise FileNotFoundError(f"[speaker.cache] 缺少 embeddings.npy: {emb_path}")
        emb = np.load(emb_path, mmap_mode="r", allow_pickle=False)
        dim = int(metadata.get("embedding_dim", 0))
        if emb.ndim != 2 or emb.shape[1] != dim or dim != 192:
            raise RuntimeError(
                f"[speaker.cache] embeddings 形状异常: {emb.shape}（期望 [N,{dim}]）")
        if emb.shape[0] != len(index):
            raise RuntimeError(
                f"[speaker.cache] embeddings 行数 {emb.shape[0]} 与 index 条数 {len(index)} 不一致")
        if emb.dtype != np.float32:
            raise RuntimeError(f"[speaker.cache] embeddings dtype={emb.dtype} != float32")
        if quality and len(quality) != len(index):
            raise RuntimeError(
                f"[speaker.cache] quality.jsonl 条数 {len(quality)} 与 index {len(index)} 不一致")
        if not quality:
            quality = [{} for _ in index]
        return cls(cache_dir, metadata, index, quality, emb)


def write_cache(out_dir: str, metadata: dict, rows: list[dict], embeddings: np.ndarray,
                quality: list[dict] | None = None) -> SpeakerEmbeddingCache:
    """原子写缓存目录（embeddings/index/quality/metadata）。"""
    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.ndim != 2 or emb.shape[1] != 192:
        raise ValueError(f"[speaker.cache] embeddings 形状需为 [N,192]，实际 {emb.shape}")
    if not np.isfinite(emb).all():
        raise ValueError("[speaker.cache] embeddings 含 NaN/Inf")
    if len(rows) != emb.shape[0]:
        raise ValueError(f"[speaker.cache] rows 条数 {len(rows)} != embeddings 行数 {emb.shape[0]}")
    if quality is None:
        quality = [{} for _ in rows]
    if len(quality) != len(rows):
        raise ValueError(f"[speaker.cache] quality 条数 {len(quality)} != rows 条数 {len(rows)}")
    out_dir = resolve_repo_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    def _save_emb(p):
        with open(p, "wb") as fh:
            np.save(fh, emb, allow_pickle=False)

    _write_atomic(os.path.join(out_dir, "embeddings.npy"), _save_emb)

    def _save_jsonl(path, items):
        def _w(tmp):
            with open(tmp, "w", encoding="utf-8") as fh:
                for it in items:
                    fh.write(json.dumps(it, ensure_ascii=False) + "\n")
        _write_atomic(path, _w)

    _save_jsonl(os.path.join(out_dir, "index.jsonl"), rows)
    _save_jsonl(os.path.join(out_dir, "quality.jsonl"), quality)

    meta = dict(metadata)
    meta["num_rows"] = int(emb.shape[0])

    def _save_meta(tmp):
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)

    _write_atomic(os.path.join(out_dir, "metadata.json"), _save_meta)
    return SpeakerEmbeddingCache.load(out_dir, expected=None)
