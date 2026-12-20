"""WORLD 特征后端统一入口（r3 消融：以 torchscriptworld 替代 pyworld）。

背景：本机 site-packages 的 `pyworld` 是一个仅含占位实现的 stub（dio/cheaptrick
返回全零，且无 d4c），真实特征提取会静默产出零 F0/mcep/bap 或直接 AttributeError。
因此这里统一**优先**使用 `torchscriptworld`（TorchScript WORLD），仅在缺失时回退
真正的 pyworld。所有后端输出统一为 numpy float64/float32，形状与 pyworld 一致：

    dio(wav, fs, frame_period=5.0) -> (f0[T], t[T])
    stonemask(wav, f0, t, fs) -> f0[T]
    cheaptrick(wav, f0, t, fs, fft_size=1024) -> sp[T, fft_size//2+1]
    d4c(wav, f0, t, fs, fft_size=1024) -> ap[T, fft_size//2+1]
    code_spectral_envelope(sp, fs, order) -> mcep[T, order]
    code_aperiodicity(ap, fs) -> bap[T, n_bands]

同一进程内重复调用会缓存后端对象；可通过环境变量
`SVS_WORLD_BACKEND=torchscriptworld|pyworld` 强制指定。
"""
from __future__ import annotations

import os

import numpy as np

_BACKEND = None
_BACKEND_NAME = None


def _np(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


class _TorchScriptWorld:
    name = "torchscriptworld"

    @staticmethod
    def _t(x, keep_shape=False):
        import torch

        t = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        if not keep_shape:
            t = t.reshape(-1)
        return t.contiguous()

    def dio(self, wav, fs, frame_period=5.0, **kw):
        import torchscriptworld as tw

        f0, t = tw.dio(self._t(wav), float(fs), frame_period=float(frame_period), **kw)
        return _np(f0).astype(np.float64), _np(t).astype(np.float64)

    def stonemask(self, wav, f0, t, fs, **kw):
        import torchscriptworld as tw

        out = tw.stonemask(self._t(wav), self._t(f0), self._t(t), float(fs), **kw)
        return _np(out).astype(np.float64)

    def cheaptrick(self, wav, f0, t, fs, fft_size=1024, **kw):
        import torchscriptworld as tw

        out = tw.cheaptrick(self._t(wav), self._t(f0), self._t(t), float(fs),
                            fft_size=int(fft_size), **kw)
        return _np(out).astype(np.float64)

    def d4c(self, wav, f0, t, fs, fft_size=1024, **kw):
        import torchscriptworld as tw

        out = tw.d4c(self._t(wav), self._t(f0), self._t(t), float(fs),
                     fft_size=int(fft_size), **kw)
        return _np(out).astype(np.float64)

    def code_spectral_envelope(self, sp, fs, order, **kw):
        import torchscriptworld as tw

        out = tw.code_spectral_envelope(self._t(sp, keep_shape=True), float(fs), int(order), **kw)
        return _np(out).astype(np.float64)

    def code_aperiodicity(self, ap, fs, **kw):
        import torchscriptworld as tw

        out = tw.code_aperiodicity(self._t(ap, keep_shape=True), float(fs), **kw)
        return _np(out).astype(np.float64)

    def harvest(self, wav, fs, **kw):
        import torchscriptworld as tw

        f0, t = tw.harvest(self._t(wav), float(fs), **kw)
        return _np(f0).astype(np.float64), _np(t).astype(np.float64)


class _PyWorld:
    name = "pyworld"

    def __init__(self, mod):
        self._pw = mod

    def __getattr__(self, name):
        return getattr(self._pw, name)


def get_world_backend(prefer=None):
    """返回 WORLD 后端对象；优先 torchscriptworld（真实实现）。"""
    global _BACKEND, _BACKEND_NAME
    if _BACKEND is not None:
        return _BACKEND
    choice = str(prefer or os.environ.get("SVS_WORLD_BACKEND", "torchscriptworld")).lower()
    if choice not in ("torchscriptworld", "pyworld"):
        raise ValueError(f"未知 SVS_WORLD_BACKEND={choice!r}")
    errors = []
    order = ("torchscriptworld", "pyworld") if choice == "torchscriptworld" else ("pyworld", "torchscriptworld")
    for name in order:
        if name == "torchscriptworld":
            try:
                import torchscriptworld  # noqa: F401
            except ImportError as exc:
                errors.append(f"torchscriptworld: {exc}")
                continue
            _BACKEND = _TorchScriptWorld()
            _BACKEND_NAME = "torchscriptworld"
            return _BACKEND
        try:
            import pyworld as pw
        except ImportError as exc:
            errors.append(f"pyworld: {exc}")
            continue
        # 本机 pyworld stub 缺少 d4c，真实特征提取无法工作；直接跳过 stub。
        if not hasattr(pw, "d4c") or not hasattr(pw, "code_spectral_envelope"):
            errors.append("pyworld: stub/incomplete (missing d4c/code_spectral_envelope)")
            continue
        _BACKEND = _PyWorld(pw)
        _BACKEND_NAME = "pyworld"
        return _BACKEND
    raise ImportError("需要可用的 WORLD 后端（torchscriptworld 或完整 pyworld）: " + "; ".join(errors))


def backend_name():
    if _BACKEND_NAME is None:
        get_world_backend()
    return _BACKEND_NAME
