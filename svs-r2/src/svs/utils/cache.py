"""渲染缓存（专家第三轮 Round 1：L0 Singer Cache / L1 Score Cache）。

按输入内容哈希缓存「音色编译结果」与「乐谱编码结果」；命中时跳过对应编码器，
未命中自动重算。缓存只用于推理/编辑场景，不参与训练；调用方需保证模型权重
未变（缓存在 SVSSystem 实例内部使用，模型更新后请新建缓存或 clear()）。
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np
import torch


def _feed(h: "hashlib._Hash", obj):
    if obj is None:
        h.update(b"N;")
    elif isinstance(obj, bool):
        h.update(b"B1;" if obj else b"B0;")
    elif isinstance(obj, (int, np.integer)):
        h.update(f"I{int(obj)};".encode())
    elif isinstance(obj, (float, np.floating)):
        h.update(f"F{float(obj):.9g};".encode())
    elif isinstance(obj, str):
        h.update(b"S" + obj.encode("utf-8") + b";")
    elif torch.is_tensor(obj):
        t = obj.detach().to("cpu").contiguous()
        h.update(f"T{tuple(t.shape)}:{t.dtype}:{obj.device};".encode())
        try:
            raw = t.numpy()
        except TypeError:
            # bfloat16 等 numpy 不支持 dtype：转 float32（bf16 可精确表示）
            raw = t.float().numpy()
        h.update(raw.tobytes())
    elif isinstance(obj, np.ndarray):
        a = np.ascontiguousarray(obj)
        h.update(f"A{a.shape}:{a.dtype};".encode())
        h.update(a.tobytes())
    elif isinstance(obj, dict):
        h.update(b"D{")
        for k in sorted(obj.keys(), key=str):
            _feed(h, k)
            _feed(h, obj[k])
        h.update(b"}")
    elif isinstance(obj, (list, tuple)):
        h.update(b"L[")
        for x in obj:
            _feed(h, x)
        h.update(b"]")
    else:
        h.update(b"R" + repr(obj).encode("utf-8") + b";")


def tensor_key(*objs) -> str:
    """对张量/标量/容器求稳定内容哈希（用于缓存失效判断）。"""
    h = hashlib.sha1()
    for o in objs:
        _feed(h, o)
    return h.hexdigest()


class RenderCache:
    """LRU 缓存：singer（ref_mel→compiled singer）与 score（乐谱→编码输出）。"""

    def __init__(self, max_entries: int = 8):
        self.max_entries = int(max_entries)
        self._singer: "OrderedDict[str, dict]" = OrderedDict()
        self._score: "OrderedDict[str, dict]" = OrderedDict()
        self._phrase: "OrderedDict[str, tuple]" = OrderedDict()
        self.hits = {"singer": 0, "score": 0, "phrase": 0}
        self.misses = {"singer": 0, "score": 0, "phrase": 0}
        self._owner = None

    def bind(self, owner):
        """把缓存绑定到模型指纹；换模型/重载权重/换设备时自动清空（避免静默错配）。"""
        if self._owner is not None and self._owner != owner:
            self.clear()
        self._owner = owner
        return self

    def _get(self, store, key):
        if key in store:
            store.move_to_end(key)
            return store[key]
        return None

    def _put(self, store, key, value):
        store[key] = value
        store.move_to_end(key)
        while len(store) > self.max_entries:
            store.popitem(last=False)

    @staticmethod
    def _detach(value):
        if torch.is_tensor(value):
            return value.detach()
        if isinstance(value, dict):
            return {k: RenderCache._detach(v) for k, v in value.items()}
        if isinstance(value, tuple):
            return tuple(RenderCache._detach(v) for v in value)
        if isinstance(value, list):
            return [RenderCache._detach(v) for v in value]
        return value

    def get_singer(self, key):
        v = self._get(self._singer, key)
        self.hits["singer"] += int(v is not None)
        self.misses["singer"] += int(v is None)
        return v

    def put_singer(self, key, value):
        self._put(self._singer, key, self._detach(value))

    def get_score(self, key):
        v = self._get(self._score, key)
        self.hits["score"] += int(v is not None)
        self.misses["score"] += int(v is None)
        return v

    def put_score(self, key, value):
        # score 是 dict[str, Tensor]；detach 避免缓存持有训练计算图
        self._put(self._score, key, self._detach(value))

    def get_phrase(self, key):
        v = self._get(self._phrase, key)
        self.hits["phrase"] += int(v is not None)
        self.misses["phrase"] += int(v is None)
        if v is None:
            return None
        # 返回克隆，防止调用方原地修改返回张量污染缓存
        if isinstance(v, tuple):
            return tuple(x.clone() if torch.is_tensor(x) else x for x in v)
        return v

    def put_phrase(self, key, value):
        # value = (wav, acoustic)；detach + clone 避免缓存持有计算图/别名
        def _clone(x):
            if torch.is_tensor(x):
                return x.detach().clone()
            if isinstance(x, tuple):
                return tuple(_clone(y) for y in x)
            if isinstance(x, dict):
                return {k: _clone(y) for k, y in x.items()}
            return x
        self._put(self._phrase, key, _clone(value))

    def clear(self):
        self._singer.clear()
        self._score.clear()
        self._phrase.clear()
        self.hits = {"singer": 0, "score": 0, "phrase": 0}
        self.misses = {"singer": 0, "score": 0, "phrase": 0}
        # 保留 _owner：续用同一模型指纹；bind 发现变化时再清一次

    def stats(self):
        return {"singer_hits": self.hits["singer"], "singer_misses": self.misses["singer"],
                "score_hits": self.hits["score"], "score_misses": self.misses["score"],
                "phrase_hits": self.hits["phrase"], "phrase_misses": self.misses["phrase"],
                "singer_entries": len(self._singer), "score_entries": len(self._score),
                "phrase_entries": len(self._phrase)}
