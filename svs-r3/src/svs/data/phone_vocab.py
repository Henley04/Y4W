"""日语歌声音素词表与 padding 谓词（专家建议 2026-12-16 落地）。

核心修复：有效静音（SIL/PAU）与无效填充（PAD）不再共享同一 ID。
- PAD=0 仅表示无效填充；有效静音/特殊事件使用独立 ID（SIL=1, PAU=2, BR=3, CL=4, N=5）。
- 新数据（合成/对齐适配器）从 FIRST_FREE_ID=6 起分配普通音素。
- 兼容旧数据：旧 npz 中 phn_id=0 且 dur>0 仍按「有时长的停顿」纳入有效音素，
  只有 `(phn_id == PAD_ID) & (dur <= 0)` 才是 padding；新数据不再把 pau 写成 0。
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

PAD_ID = 0
SIL_ID = 1
PAU_ID = 2
BR_ID = 3
CL_ID = 4
N_ID = 5
FIRST_FREE_ID = 6

# 特殊事件/静音词表：对齐适配器保留这些 ID，普通音素不再占用。
RESERVED_TOKENS = {
    "pad": PAD_ID,
    "PAD": PAD_ID,
    "sil": SIL_ID,
    "SIL": SIL_ID,
    "pau": PAU_ID,
    "PAU": PAU_ID,
    "br": BR_ID,
    "BR": BR_ID,
    "AP": BR_ID,
    "ap": BR_ID,
    "<AP>": BR_ID,
    "<ap>": BR_ID,
    "<SP>": PAU_ID,
    "<sp>": PAU_ID,
    "<SIL>": SIL_ID,
    "<BR>": BR_ID,
    "<CL>": CL_ID,
    "cl": CL_ID,
    "CL": CL_ID,
    "N": N_ID,
    "n": N_ID,
}


def padding_mask(phn_id, phn_dur):
    """True=padding。只有 PAD 且无时长才算填充；有时长的 phn_id=0 兼容为旧 pau。"""
    return (phn_id == PAD_ID) & (phn_dur <= 0)


def valid_mask(phn_id, phn_dur):
    """True=有效音素（含有时长的静音/事件/普通音素）。"""
    return ~padding_mask(phn_id, phn_dur)


# ---- 第五轮 3.1：发音类别（articulation_class），帧级 one-hot 条件 ----
# 类别编号：0=PAD, 1=静音/呼吸, 2=促音, 3=拨音/鼻音, 4=元音/半元音, 5=辅音, 6=未知
# 审查整改：类别必须由 config/phone_map_ja.json 的「符号」自动生成，禁止在代码里
# 手写一份硬编码 ID 集合（词表 ID 变动时 LUT 自动跟随）；未知 ID 不静默归入辅音。
ART_PAD = 0
ART_SILENCE = 1
ART_GEMINATE = 2
ART_NASAL = 3
ART_VOWEL = 4
ART_CONSONANT = 5
ART_UNKNOWN = 6
ART_NUM_CLASSES = 7
# 帧条件里 articulation 以 one-hot 表达（不是归一化标量，避免伪造序关系）
ART_FEATURE_DIM = ART_NUM_CLASSES

_SILENCE_SYMBOLS = {
    "SIL", "PAU", "BR", "AP", "<SP>", "<sp>", "<AP>", "<ap>", "<SIL>", "<BR>",
    "pau", "sil", "ap", "br", "xx",
}
_VOWEL_SYMBOLS = {
    "a", "e", "i", "o", "ɨ", "ɯ",
    "aː", "eː", "iː", "oː", "ɨː", "ɯː",
    "j", "w", "v",  # 半元音/滑音并入元音类（与原 _VOWEL_IDS 语义一致）
}
_NASAL_SYMBOLS = {"N", "m", "mʲ", "n", "nː", "ŋ", "ɲ"}
_GEMINATE_SYMBOLS = {"CL", "tː"}
# 显式辅音符号集合（来自 config/phone_map_ja.json 的 IPA 音素）；不在任何类别集合
# 里的符号（含新增/拼错的未知符号）一律 ART_UNKNOWN，不得静默归入辅音。
_CONSONANT_SYMBOLS = {
    "b", "bʲ", "c", "d", "dz", "dʑ", "h", "k", "kʲ", "p", "pʲ", "s", "t", "ts",
    "tɕ", "z", "ç", "ɕ", "ɟ", "ɡ", "ɡʲ", "ɸ", "ɾ", "ɾʲ", "ʑ", "dʲ", "tʲ", "ɸʲ",
}


def classify_phone_symbol(symbol: str) -> int:
    """单一符号 -> 发音类别；未知符号返回 ART_UNKNOWN（不静默归入辅音）。"""
    s = str(symbol)
    if s in ("PAD", "pad"):
        return ART_PAD
    if s in _SILENCE_SYMBOLS or (s.startswith("<") and s.endswith(">")):
        return ART_SILENCE
    if s in _GEMINATE_SYMBOLS:
        return ART_GEMINATE
    if s in _NASAL_SYMBOLS:
        return ART_NASAL
    if s in _VOWEL_SYMBOLS:
        return ART_VOWEL
    if s in _CONSONANT_SYMBOLS:
        return ART_CONSONANT
    return ART_UNKNOWN


def _default_phone_map_path() -> str:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(root, "config", "phone_map_ja.json")


@lru_cache(maxsize=8)
def _phone_map_id_classes(path: str, _mtime_ns: int = 0, _size: int = 0):
    """读取 phone_map_ja.json，返回 id -> 类别 dict（缓存键含 mtime/size，改词表自动失效）。"""
    with open(path, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    id_to_cls = {}

    def _put(pid, cls, sym):
        pid = int(pid)
        old = id_to_cls.get(pid)
        if old is not None and old != cls:
            raise ValueError(
                f"[phone_vocab] phone_map ID={pid} 被多个不同类别的符号占用: "
                f"{old} vs {cls} ({sym!r})")
        id_to_cls[pid] = cls

    for sym, pid in (doc.get("reserved_ids") or {}).items():
        _put(pid, classify_phone_symbol(sym), sym)
    for sym, pid in (doc.get("phones") or {}).items():
        _put(pid, classify_phone_symbol(sym), sym)
    return id_to_cls


def build_articulation_lut(n_phonemes: int, phone_map_path: str | None = None):
    """按 config/phone_map_ja.json 的符号生成 ID -> 类别 LUT（list[int]）。

    - 词表内每个 ID 只对应一个类别；未在词表出现的 ID（如合成数据越界）=> ART_UNKNOWN；
    - 词表 ID 改动后 LUT 自动跟随（不依赖手写 ID 集合）。
    """
    path = str(phone_map_path or _default_phone_map_path())
    st = os.stat(path)
    id_to_cls = _phone_map_id_classes(path, int(st.st_mtime_ns), int(st.st_size))
    n = int(n_phonemes)
    return [int(id_to_cls.get(i, ART_UNKNOWN)) for i in range(n)]


@lru_cache(maxsize=16)
def _articulation_lut_tensor_cached(path: str, _mtime_ns: int, _size: int, device_str: str):
    import torch
    id_to_cls = _phone_map_id_classes(path, _mtime_ns, _size)
    max_id = max(id_to_cls, default=-1)
    n = max(max_id + 1, 1)
    # 末位哨兵 = ART_UNKNOWN：越界 ID 直接 clamp 到哨兵，无需每次前向 phn_id.max().item()
    # （.item() 在 CUDA 上会触发一次设备同步）。
    values = [int(id_to_cls.get(i, ART_UNKNOWN)) for i in range(n)] + [ART_UNKNOWN]
    return torch.tensor(values, dtype=torch.long, device=device_str)


def build_articulation_lut_tensor(device="cpu", phone_map_path: str | None = None):
    """按设备与词表 mtime/size 缓存 articulation LUT 张量（末位为越界哨兵 ART_UNKNOWN）。

    训练/推理每次前向复用它，不再重建 1024 长度列表与新张量。
    """
    path = str(phone_map_path or _default_phone_map_path())
    st = os.stat(path)
    return _articulation_lut_tensor_cached(
        path, int(st.st_mtime_ns), int(st.st_size), str(device))
