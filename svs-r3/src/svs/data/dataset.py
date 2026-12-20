"""数据集：manifest(JSONL) 指向按版本缓存的特征 npz；支持纯合成数据用于 smoke。"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset

from .synthetic import synthesize_batch_numpy
from .reference import build_reference_selection, track_keys, tracks_overlap
from svs.utils.duration import normalize_phn_dur
from svs.speaker.config import get_speaker_cfg, validate_speaker_config, ROUTE_PRETRAINED
from svs.speaker.cache import SpeakerEmbeddingCache, expected_cache_metadata
from svs.speaker.enrollment import select_reference_embedding


class SVSDataset(Dataset):
    """每项为 dict of numpy 数组；字段见 synthetic.synthesize_batch_numpy。"""

    def __init__(self, manifest: str | None = None, cfg=None, synthetic=False, n_items=64):
        self.cfg = cfg
        self.synthetic = synthetic
        self._no_augment = False   # 验证/推理视图置 True，禁训练期随机增广
        self._spk_cfg = get_speaker_cfg(cfg) if cfg is not None else {"route": "legacy"}
        self.speaker_route = str(self._spk_cfg.get("route", "legacy"))
        self._spk_cache = None
        self._spk_rows_by_singer = None
        self._spk_quality = None
        self.items: List[Dict] = []
        if synthetic:
            rng = np.random.RandomState(0)
            for i in range(n_items):
                self.items.append(synthesize_batch_numpy(cfg, rng, item=i))
        else:
            with open(manifest, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        self.items.append(json.loads(line))
        # 2026-12-19：预算真实数据的参考选择，__getitem__/审计复用同一真值。
        self._ref_selections = (None if synthetic else
                                build_reference_selection(self.items))
        if self.speaker_route == ROUTE_PRETRAINED and not synthetic:
            self._init_speaker_cache()

    def _init_speaker_cache(self):
        """pretrained_external 路线：加载并校验身份 embedding 缓存（指纹不匹配即报错）。"""
        spk = validate_speaker_config(self.cfg)
        expected = expected_cache_metadata(self.cfg, require_weight_file=True)
        cache = SpeakerEmbeddingCache.load(spk.cache.cache_dir, expected=expected, strict=True)
        self._spk_cache = cache
        self._spk_quality = cache.quality_scores
        rows_by_singer = {}
        for i, meta in enumerate(cache.index):
            singer = str(meta.get("singer_id", meta.get("spk_id", "")))
            if singer in ("", "None"):
                continue
            rows_by_singer.setdefault(singer, []).append((i, meta))
        self._spk_rows_by_singer = rows_by_singer
        print(f"[speaker.cache] 已加载 {cache.cache_dir}: {cache.num_rows} 条参考片段 / "
              f"{len(rows_by_singer)} 名歌手")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        # 全量200Hz：phn_dur 落盘为 ms，读取端转成 200Hz 帧（5ms/帧）。
        # 旧 npz 无 dur_unit 时按帧原样兼容（旧数据仍是 50Hz 帧，由调用方决定）。
        frame_rate = float(getattr(getattr(self.cfg, "data", None), "mel_frame_rate", 200.0)) \
            if self.cfg is not None else 200.0
        if self.synthetic:
            item = normalize_phn_dur(self.items[idx], frame_rate)
            if self.speaker_route == ROUTE_PRETRAINED:
                item = self._attach_synthetic_speaker_ref(dict(item), idx)
        else:
            path = self.items[idx]["feature_path"]
            d = dict(np.load(path, allow_pickle=False))
            # 2026-12-19 审计：manifest 的 singer_id/track_id/audio_path/id/source 等
            # 标量元数据只在 npz 中不存在时补入——绝不覆盖 npz 的数组字段（单一真源）。
            meta = self.items[idx]
            for k, v in meta.items():
                if k in d or isinstance(v, np.ndarray):
                    continue
                if isinstance(v, (str, int, float, bool)):
                    d[k] = v
            # 缺字段的旧 npz：用 01 同款选择函数补齐实际回退标记/参考 id。
            if self._ref_selections is not None and idx < len(self._ref_selections):
                sel = self._ref_selections[idx]
                d.setdefault("reference_is_target", int(sel["reference_is_target"]))
                d.setdefault("reference_id", sel["reference_id"])
                d.setdefault("selection_method", sel["selection_method"])
            item = normalize_phn_dur(d, frame_rate)
            if self.speaker_route == ROUTE_PRETRAINED:
                item = self._attach_cached_speaker_ref(item, idx)
        # 方案§4：训练期时长抖动 + pitch-bend 增广（cfg.data.augment_enabled 默认关闭）。
        # 放在 normalize 之后：phn_dur 已是 200Hz 帧，增广内部保持总帧数不变。
        # 子代理审查 P1：验证集不得增广（否则早停监控被抖动/移调的分布），
        # 验证视图由 clone_without_augment() 置 _no_augment=True。
        if self.cfg is not None and not self._no_augment:
            from .augment import apply_augmentations
            item = apply_augmentations(item, self.cfg, idx)
        return item

    def _attach_synthetic_speaker_ref(self, item: Dict, idx: int) -> Dict:
        """合成数据：确定性 192 维合成原始身份向量（同一歌手可复用同一基向量）。"""
        singer = int(np.asarray(item.get("spk_id", item.get("singer_id", 0))).reshape(-1)[0])
        rs = np.random.RandomState((singer * 131 + 7) & 0x7FFFFFFF)
        base = rs.randn(192).astype(np.float32)
        base /= max(1e-6, float(np.linalg.norm(base)))
        seed = int(getattr(getattr(self.cfg, "train", None), "seed", 0) or 0)
        rs2 = np.random.RandomState((seed * 1000003 + idx) & 0x7FFFFFFF)
        v = base + 0.05 * rs2.randn(192).astype(np.float32)
        v /= max(1e-6, float(np.linalg.norm(v)))
        item["ref_spk_raw"] = v.astype(np.float32)
        item["ref_spk_count"] = np.int64(1)
        item["reference_is_target"] = np.int64(0)
        item["singer_id"] = np.int64(singer)
        item["selection_method"] = "synthetic_ref_spk"
        return item

    def _attach_cached_speaker_ref(self, item: Dict, idx: int) -> Dict:
        """真实数据：从同歌手不同规范曲目参考池抽 1–5 段并聚合为 ref_spk_raw [192]。"""
        if self._spk_cache is None or self._spk_rows_by_singer is None:
            raise RuntimeError("[speaker.cache] 未加载身份 embedding 缓存")
        singer = str(item.get("singer_id", item.get("spk_id", "")))
        rows = self._spk_rows_by_singer.get(singer)
        if not rows:
            raise RuntimeError(
                f"NO_CROSS_TRACK_REFERENCE: 歌手 {singer} 在缓存 "
                f"{self._spk_cache.cache_dir} 中没有任何参考片段（idx={idx}）")
        sel = select_reference_embedding(
            item, rows, self._spk_cache.embeddings,
            policy=self._spk_cfg.get("reference_policy"),
            seed=int(getattr(getattr(self.cfg, "train", None), "seed", 0) or 0),
            idx=idx, quality=self._spk_quality,
        )
        item["ref_spk_raw"] = sel["embedding"]
        item["ref_spk_count"] = np.int64(sel["count"])
        item["ref_spk_requested_count"] = np.int64(sel["requested_count"])
        item["reference_is_target"] = np.int64(0)
        item["selection_method"] = "cache_cross_track"
        return item

    def speaker_reference_audit(self, train_ids=None, val_ids=None, forbid: bool = True) -> dict:
        """V2 参考池审计：统计是否存在无合法跨曲参考的样本（不逐条重采样）。"""
        n = len(self.items)
        if self.synthetic or self._spk_rows_by_singer is None:
            return {"route": self.speaker_route, "source": "synthetic",
                    "total": n, "fallback": 0, "fallback_ids": []}
        train_ids = list(train_ids if train_ids is not None else range(n))
        val_ids = list(val_ids or [])
        fallback_ids = []
        by_singer = {}
        for i in range(n):
            meta = self.items[i] if isinstance(self.items[i], dict) else {}
            singer = str(meta.get("singer_id", meta.get("spk_id", "")))
            rows = self._spk_rows_by_singer.get(singer) or []
            tk = track_keys(meta, idx=i)
            ok = any(not tracks_overlap(tk, track_keys(r, idx=ri)) for ri, r in rows)
            if not ok:
                fallback_ids.append(i)
                by_singer[singer] = by_singer.get(singer, 0) + 1
        report = {
            "route": self.speaker_route,
            "source": "speaker_cache_cross_track",
            "cache_dir": self._spk_cache.cache_dir,
            "total": n,
            "train_total": len(train_ids),
            "val_total": len(val_ids),
            "fallback": len(fallback_ids),
            "fallback_ids": fallback_ids[:50],
            "by_singer": by_singer,
            "selection_method": "cache_cross_track",
        }
        if forbid and fallback_ids:
            raise RuntimeError(
                f"[speaker.ref][FATAL] {len(fallback_ids)}/{n} 条样本无合法跨曲参考"
                f"（NO_CROSS_TRACK_REFERENCE），示例 idx={fallback_ids[:5]}；"
                f"禁止回退目标自身，请补全缓存参考池")
        return report

    def clone_without_augment(self):
        """返回共享 items/cfg 但禁用增广的浅拷贝，供验证 loader 用（避免 val 泄漏）。"""
        import copy
        other = copy.copy(self)
        other._no_augment = True
        return other


def read_manifest(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def write_manifest(path: str, items: List[Dict]):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")


def collate(batch: List[Dict], cfg) -> Dict[str, torch.Tensor]:
    """按 batch 内实际最大长度对齐（50Hz/200Hz 各自等比例）；不足补零。

    2026-12-17：不再统一截断到 cfg.data.max_frames。GTSinger 原生段 ~11.6s、
    私仓乐句 10-30s 等变长样本在同一 batch 内以最长样本为准，训练侧靠 valid_len
    mask 排除 padding；synthetic/固定长度数据结果与旧行为一致。
    """
    ds = int(cfg.model.ds_factor)
    def _t50(b):
        lens = []
        for k in ("f0_50", "controls", "controls_raw"):
            if k in b:
                lens.append(int(np.asarray(b[k]).shape[-1]))
        for k in ("acoustic", "f0", "voicing", "boundary", "f0_baseline",
                  "bap_voiced_mean", "vib_residual_cents", "mel", "mcep", "bap"):
            if k in b:
                lens.append(int(math.ceil(np.asarray(b[k]).shape[-1] / float(ds))))
        for k in ("ssl_units", "ssl_pooled"):
            if k in b:
                lens.append(int(math.ceil(np.asarray(b[k]).shape[-1] / float(ds))))
        return max(lens) if lens else int(cfg.data.max_frames)
    T = max((_t50(b) for b in batch), default=int(cfg.data.max_frames))
    L = max(int(b["phn_id"].shape[0]) for b in batch)
    keys_np = [
        "acoustic", "mcep", "bap", "mel", "f0", "voicing", "ssl_units", "phn_id",
        "phn_dur", "note_pitch", "f0_50", "voicing_50", "ref_mel", "ssl_pooled",
        "boundary", "reliable", "spk_id", "wav", "wav_48k",
        # 第八轮 F12：参考是否退化为目标自身（01 落盘的审计标记）。进 batch 供
        # 评测/审计过滤；warning 计数在 build/collate 侧，不改训练 loss 数值。
        "reference_is_target",
        # 控制量（清单第 1 步）：controls 为 [6,T50]，其余为审计/训练曲线 [T200]
        "controls", "controls_raw", "f0_baseline", "bap_voiced_mean", "vib_residual_cents",
        # V2 身份路线：预计算冻结编码器原始 embedding [B,192]（legacy 路线无此字段则跳过）
        "ref_spk_raw", "ref_spk_count", "ref_spk_requested_count",
    ]
    out = {}
    B = len(batch)
    # 有效帧数：真实数据必须显式给出；缺失时按 f0 长度推断，避免 padding 被当监督
    valid = []
    for b in batch:
        if "valid_len" in b:
            valid.append(int(np.asarray(b["valid_len"]).reshape(-1)[0]))
        elif "f0" in b:
            valid.append(min(int(np.asarray(b["f0"]).shape[-1]), T * cfg.model.ds_factor))
        elif "acoustic" in b:
            valid.append(min(int(np.asarray(b["acoustic"]).shape[-1]), T * cfg.model.ds_factor))
        else:
            valid.append(T * cfg.model.ds_factor)
    out["valid_len"] = torch.tensor(valid, dtype=torch.long)
    for k in keys_np:
        # 第八轮 F6（P2）：旧 `if k not in batch[0]: continue` 用首样本决定整批
        # 字段——首缺则整批丢字段（11 静默退回伪源），首有而后缺则 KeyError 崩。
        # 真实 800h 缓存分批处理/新旧 npz 混用时常见。改为：字段在任一 item 出现
        # 就处理，缺失 item 保持 arr 初始化默认（零/vae_mean/log静音）并告警一次。
        present = [i for i, b in enumerate(batch) if k in b]
        if not present:
            continue
        items_present = [(i, batch[i]) for i in present]
        if len(present) < B:
            import sys as _sys
            print(f"[collate][WARN] 字段 {k} 仅在 {len(present)}/{B} 条样本出现；"
                  f"缺失者补默认值（可能是新旧 npz 混用或部分未跑 00b/--enrich）",
                  file=_sys.stderr)
        if k in ("wav", "wav_48k"):
            # 变长波形按字段自身长度补齐：48k 约为 wav 的 2 倍，既不能用 batch[0]
            # 的宽度，也不能借用 wav 的宽度，取本字段在 batch 内的最大值。
            width = max(int(np.asarray(b[k]).shape[0]) for _, b in items_present)
            arr = np.zeros((B, width), dtype=np.float32)
            for i, b in items_present:
                v = np.asarray(b[k], dtype=np.float32).reshape(-1)
                n = min(v.shape[0], width)
                arr[i, :n] = v[:n]
            out[k] = torch.from_numpy(arr)
            continue
        if k in ("spk_id", "reference_is_target", "ref_spk_count", "ref_spk_requested_count"):
            # 标量字段保持 [B]；否则通用 else 分支会把标量广播成 [B,T]。
            # reference_is_target（第八轮 F12）：0=同人异句参考，1=回退目标自身。
            arr = np.zeros((B,), dtype=np.int64)
            for i, b in items_present:
                arr[i] = int(np.asarray(b[k]).reshape(-1)[0])
            out[k] = torch.from_numpy(arr)
            continue
        if k == "ref_spk_raw":
            # V2 身份路线：所有样本都必须有合法 192 维原始向量，缺失/非有限直接报错
            # （不静默填零——零向量经 normalize 会产生任意方向伪身份）。
            if len(present) != B:
                raise RuntimeError(
                    f"[collate][FATAL] ref_spk_raw 仅 {len(present)}/{B} 条样本存在；"
                    "pretrained_external 路线禁止缺参考静默回退")
            arr = np.zeros((B, 192), dtype=np.float32)
            for i, b in items_present:
                v = np.asarray(b[k], dtype=np.float32).reshape(-1)
                if v.shape[0] != 192:
                    raise RuntimeError(f"[collate][FATAL] ref_spk_raw 维度 {v.shape[0]} != 192")
                if not np.isfinite(v).all():
                    raise RuntimeError("[collate][FATAL] ref_spk_raw 含 NaN/Inf")
                nv = float(np.linalg.norm(v))
                if nv < 1e-6:
                    raise RuntimeError("[collate][FATAL] ref_spk_raw 为零向量")
                arr[i] = v / nv
            out[k] = torch.from_numpy(arr)
            continue
        if k == "acoustic":
            feat_dim = int(cfg.model.feat_dim)
            arr = np.zeros((B, feat_dim, T * cfg.model.ds_factor), dtype=np.float32)
            # 80维 log-mel(dB)：0 是满量程而非静音。padding 必须填 VAE checkpoint
            # 的 per-band logmsp_mean，使归一化域 (mean-mean)/scale = 0（中性），
            # 既不产生伪深谷也不产生满量程阶跃。仅 acoustic 如此；mcep/bap/mel/f0
            # 等其他字段仍零填充。
            mean = getattr(cfg.data, "vae_mean", 0.0)
            if isinstance(mean, (list, tuple)) and len(mean) == feat_dim:
                arr[...] = np.asarray(mean, dtype=np.float32)[:, None]  # [D,1] -> [B,D,T]
        elif k == "mcep":
            # 审计维度：与重建 feat_dim 解耦，缺省回退旧字段。
            dim = int(getattr(cfg.model, "audit_mcep_dim", cfg.model.mcep_dim))
            arr = np.zeros((B, dim, T * cfg.model.ds_factor), dtype=np.float32)
        elif k == "bap":
            dim = int(getattr(cfg.model, "audit_bap_dim", cfg.model.bap_dim))
            arr = np.zeros((B, dim, T * cfg.model.ds_factor), dtype=np.float32)
        elif k == "mel":
            arr = np.zeros((B, cfg.audio.n_mels, T * cfg.model.ds_factor), dtype=np.float32)
        elif k in ("controls", "controls_raw"):
            arr = np.zeros((B, int(cfg.model.control_dim) if hasattr(cfg.model, "control_dim") else 6, T), dtype=np.float32)
        elif k in ("f0", "voicing", "f0_baseline", "bap_voiced_mean", "vib_residual_cents"):
            arr = np.zeros((B, T * cfg.model.ds_factor), dtype=np.float32)
        elif k in ("phn_id", "phn_dur", "note_pitch"):
            arr = np.zeros((B, L), dtype=np.int64 if k == "phn_id" else np.float32)
            for i, b in items_present:
                n = b[k].shape[0]
                arr[i, :n] = b[k][:n]
            out[k] = torch.from_numpy(arr)
            continue
        elif k == "ref_mel":
            # 审查 P2-5：旧 R=batch[0] 会把变长真实 ref_mel 按首样本截断/补零；
            # 且 ref_mel 是 log(clamp(mel,1e-5))（log 域），补 0=满量程伪影。
            # 取 batch 内最大宽度，padding 填 log 域静音值（≈-11.5）。
            R = max(int(b[k].shape[-1]) for _, b in items_present)
            arr = np.full((B, cfg.audio.n_mels, R), np.log(1e-5), dtype=np.float32)
        elif k == "ssl_pooled":
            arr = np.zeros((B, cfg.model.d_model, T), dtype=np.float32)
        elif k == "boundary":
            # 全量200Hz：边界标签 200Hz，与 acoustic/h2 对齐。
            arr = np.zeros((B, T * cfg.model.ds_factor), dtype=np.float32)
        elif k in ("f0_50", "voicing_50", "reliable"):
            arr = np.zeros((B, T), dtype=np.float32)
        elif k == "ssl_units":
            arr = np.zeros((B, T), dtype=np.int64)
        else:
            arr = np.zeros((B, T), dtype=np.float32)
        for i, b in items_present:
            v = b[k]
            if k == "acoustic":
                # 第七轮 Q13：01 落盘时尾部补 0（dB 域=满量程），collate 若复制完整
                # Tframes 会覆盖掉预填的 vae_mean。按 valid_len 只复制有效部分，
                # padding 保持 vae_mean（归一化域中性 0），避免 07 把满量程伪影送入声码器。
                vl = int(np.asarray(b.get("valid_len", v.shape[-1])).reshape(-1)[0])
                n = min(vl, v.shape[-1], arr.shape[-1]); arr[i, :, :n] = v[:, :n]
            elif k in ("mcep", "bap", "mel"):
                n = min(v.shape[-1], arr.shape[-1]); arr[i, :, :n] = v[:, :n]
            elif k in ("controls", "controls_raw"):
                n = min(v.shape[-1], arr.shape[-1]); arr[i, :, :n] = v[:, :n]
            elif k in ("f0", "voicing", "f0_baseline", "bap_voiced_mean", "vib_residual_cents",
                       "f0_50", "voicing_50", "boundary", "reliable", "ssl_units"):
                n = min(v.shape[-1], arr.shape[-1]); arr[i, :n] = v[:n]
            elif k == "ssl_pooled":
                n = min(v.shape[-1], arr.shape[-1]); arr[i, :, :n] = v[:, :n]
            elif k == "ref_mel":
                n = min(v.shape[-1], arr.shape[-1]); arr[i, :, :n] = v[:, :n]
            else:
                arr[i] = v
        out[k] = torch.from_numpy(arr)
    # 2026-12-19 实验 0：验证分组（source/singer）随 batch 传递，供分面指标使用。
    # 用 batch 内动态 id 映射，非张量的 labels 保留在 batch dict 中（Trainer 只 .to 张量）。
    # ref 回退分组复用已有的 reference_is_target [B]，无需新增字段。
    from svs.train.audit import infer_singer, infer_source
    def _map_ids(fn):
        mapping, ids = {}, []
        for b in batch:
            name = str(fn(b)) if isinstance(b, dict) else "unknown"
            if name not in mapping:
                mapping[name] = len(mapping)
            ids.append(mapping[name])
        return torch.tensor(ids, dtype=torch.long), {v: k for k, v in mapping.items()}
    out["singer_ids"], out["singer_labels"] = _map_ids(infer_singer)
    out["source_ids"], out["source_labels"] = _map_ids(infer_source)
    return out
