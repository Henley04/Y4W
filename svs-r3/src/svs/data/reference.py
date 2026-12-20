"""ref_mel / ref_spk_raw 参考选择的**单一真源**（2026-12-19 评审 P0；音色路线 V2 扩展）。

legacy 路径（`reference_is_target`）：01_extract_features.py 选参考的规则：同歌手、
异 audio_path 的池；池为空时回退目标自身并落 ``reference_is_target=1``；否则按输入
行号 ``i % len(pool)`` 选一条。

V2（``speaker.route=pretrained_external``）路径：参考来自身份 embedding 缓存，必须
「同歌手 + 不同规范曲目（canonical/source track）+ 非目标自身 + 非增广兄弟」。
本模块提供两条路径共用的曲目身份键 ``track_keys`` / ``tracks_overlap``：增强样本的
``source_track_id``/``canonical_track_id``/``augmentation_parent_id`` 与父曲目
``track_id`` 共享同一原始字符串，从而在键集合层面天然判为同轨（排除）。
"""
from __future__ import annotations

import os
import re

_TRACK_KEY_FIELDS = (
    "canonical_track_id", "source_track_id", "augmentation_parent_id",
    "track_id", "audio_path",
)


def track_keys(item, idx=0) -> frozenset:
    """返回条目的规范曲目身份键集合（原始字符串，不做字段前缀）。

    同一曲目的不同派生版本（如 ``track_id=t1_speed_110, source_track_id=t1`` 与父样本
    ``track_id=t1``）至少共享父曲目字符串 ``t1``，因此 ``tracks_overlap`` 为 True。
    无任何显式字段时回退 ``id`` / ``feature_path`` 去分段后缀（``_sNNN``）。
    """
    keys = set()
    if isinstance(item, dict):
        for f in _TRACK_KEY_FIELDS:
            v = item.get(f)
            if v not in (None, ""):
                s = str(v).strip()
                if s:
                    keys.add(s)
        if not keys:
            for f in ("track_id", "id"):
                v = item.get(f)
                if v not in (None, ""):
                    keys.add(str(v).strip())
                    break
            if not keys:
                fp = item.get("feature_path")
                if fp:
                    stem = os.path.splitext(os.path.basename(str(fp)))[0]
                    stem = re.sub(r"_s\d+$", "", stem)
                    if stem:
                        keys.add(stem)
    if not keys:
        keys.add(f"__idx_{idx}__")
    return frozenset(keys)


def tracks_overlap(a: frozenset, b: frozenset) -> bool:
    """两个曲目身份键集合是否指向同一曲目/增广兄弟。"""
    return bool(set(a) & set(b))


def _singer_key(item, idx=0):
    if not isinstance(item, dict):
        return "__unknown__"
    v = item.get("singer_id", item.get("spk_id", ""))
    return str(v) if v not in (None, "") else f"__idx_{idx}__"


def _audio_key(item, idx=0):
    if not isinstance(item, dict):
        return f"__idx_{idx}__"
    for k in ("audio_path", "track_id", "id", "feature_path"):
        v = item.get(k)
        if v not in (None, ""):
            return str(v)
    return f"__idx_{idx}__"


def build_reference_selection(items):
    """对 manifest/items 预算每条样本的参考选择，返回与 items 等长的 list[dict]。

    每项含 ``reference_path`` / ``reference_is_target`` / ``selection_method`` /
    ``singer_id``。按歌手分组后**按 audio_path 首次出现顺序去重**，与 01 的
    ``by_spk``（以音频文件为单位）口径一致，避免同一曲多 segment 被误当成异句池。
    """
    singers = {}
    for i, it in enumerate(items):
        s = _singer_key(it, i)
        path = _audio_key(it, i)
        bucket = singers.setdefault(s, {"paths": [], "seen": set()})
        if path not in bucket["seen"]:
            bucket["seen"].add(path)
            bucket["paths"].append(path)
    out = []
    for i, it in enumerate(items):
        s = _singer_key(it, i)
        path = _audio_key(it, i)
        pool = [p for p in singers[s]["paths"] if p != path]
        is_fallback = not bool(pool)
        ref_path = pool[i % len(pool)] if pool else path
        out.append({
            "target_id": path,
            "reference_id": ref_path,
            "reference_is_target": bool(is_fallback),
            "selection_method": ("same_singer_other_path" if pool
                                 else "fallback_target_self"),
            "singer_id": s,
        })
    return out


def select_reference(items, idx):
    """单条便捷接口（大批量请先用 build_reference_selection 预算）。"""
    return build_reference_selection(items)[idx]
