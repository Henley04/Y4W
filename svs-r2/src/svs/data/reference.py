"""ref_mel 参考选择的**单一真源**（2026-12-19 评审 P0）。

01_extract_features.py 选参考的规则：同歌手、异 audio_path 的池；池为空时回退目标
自身并落 ``reference_is_target=1``；否则按输入行号 ``i % len(pool)`` 选一条。

此前 ref fallback 审计用 manifest/npz 字段 + 启发式推断，与真实选择路径可能漂移。
本模块把选择逻辑抽成纯函数，01 提取、数据集 __getitem__ 和审计共用同一实现：
审计不再靠猜，strict mode 的 ``forbid_ref_fallback=true`` 也不会出现「审计通过但
dataloader 仍发生回退」。
"""
from __future__ import annotations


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
