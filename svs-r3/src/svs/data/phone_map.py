"""Canonical Japanese phone mapping loader (config/phone_map_ja.json).

所有数据集（GTSinger / STARS / SoulX metadata / PJS lab）必须先经本映射转成
统一 ID，避免各适配器各自从 CSV 顺序分配导致同一音素跨数据集 ID 不一致。
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "config", "phone_map_ja.json")


@lru_cache(maxsize=4)
def load_phone_map(path: str | None = None) -> dict:
    p = path or _DEFAULT
    with open(p, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    pm = {k: int(v) for k, v in doc["reserved_ids"].items()}
    pm.update({k: int(v) for k, v in doc["phones"].items()})
    aliases = doc.get("aliases", {})
    out = dict(pm)
    for src, dst in aliases.items():
        if isinstance(dst, int):
            out[src] = int(dst)
        else:
            if dst not in pm:
                raise KeyError(f"alias {src!r} -> unknown phone {dst!r}")
            out[src] = pm[dst]
    return out


def phone_id(token: str, phone_map: dict | None = None) -> int:
    """单音素 token -> ID（先 aliases/直查；未知符号抛错而非静默分配）。"""
    pm = phone_map or load_phone_map()
    t = str(token).strip()
    if t in pm:
        return int(pm[t])
    # SoulX 风格 token：jp_s-a / jp_n-o-k-o
    if t.startswith("jp_") and "-" in t:
        raise ValueError(f"多音素 token 需先拆分: {token!r}")
    raise KeyError(f"未知音素符号 {token!r}；请加入 config/phone_map_ja.json aliases")


def split_soulx_token(token: str) -> list[str]:
    """SoulX metadata 的 phoneme token -> 音素列表（<SP> 视为单音素）。"""
    t = str(token).strip()
    if t.startswith("<") or t in ("pau", "SIL", "cl", "q"):
        return [t]
    if t.startswith("jp_"):
        t = t[3:]
    return [x for x in t.split("-") if x]
