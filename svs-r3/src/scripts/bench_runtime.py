#!/usr/bin/env python3
"""运行时分阶段基准（专家第三轮 Round 1：先 Profile 后改架构）。

输出各阶段耗时（score_encoder / lyric_entry / acoustic_decoder / controls /
vocoder）的 mean / P50 / P95 / P99、RTF、峰值内存与参数量。默认用 config/smoke
在 CPU 秒级跑通；真实验收请在有 GPU 的机器上用 --config base 跑。

运行：
  python scripts/bench_runtime.py --config smoke --seconds 0.5 --batch 1 --iters 5
  python scripts/bench_runtime.py --config base --device cuda --seconds 5 --batch 1 --out outputs/bench.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

try:                       # POSIX 有 resource；Windows 走 ctypes 峰值工作集
    import resource
except ImportError:        # pragma: no cover - Windows
    resource = None

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from svs.config import load_config, resolve_config_path
from svs.models.svs_system import SVSSystem
from svs.models.control_render import apply_controls
from svs.data.phone_vocab import PAU_ID


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_rss_mb() -> float:
    if resource is not None:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    try:   # Windows：GetProcessMemoryInfo PeakWorkingSetSize
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        c = _PMC()
        c.cb = ctypes.sizeof(c)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC),
                                               wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        if not ok:
            return 0.0
        return c.PeakWorkingSetSize / (1024.0 ** 2)
    except Exception:
        return 0.0


def _pct(xs, q):
    if not xs:
        return 0.0
    s = sorted(xs)
    k = min(len(s) - 1, max(0, int(round((q / 100.0) * (len(s) - 1)))))
    return float(s[k])


def make_inputs(cfg, frames: int, batch: int = 1, device="cpu"):
    """构造总帧数恰为 frames 的合成乐谱/条件张量（仅用于计时）。"""
    device = torch.device(device)
    frames = max(4, int(frames))
    n_ph = int(getattr(cfg.data, "n_phonemes", 64))
    L = max(2, min(16, frames // 4))
    base = max(1, frames // L)
    dur = torch.full((batch, L), float(base), dtype=torch.float32, device=device)
    dur[:, 0] += float(frames - base * L)
    lo = 1
    if n_ph > 6:
        lo = 6  # 避开 PAD/SIL/PAU/BR/CL/N 特殊 ID
    phn = torch.randint(lo, n_ph, (batch, L), dtype=torch.long, device=device)
    phn[:, 0] = PAU_ID if n_ph > PAU_ID else 1
    pitch = torch.empty((batch, L), dtype=torch.float32, device=device).uniform_(55, 80)
    ref_mel = torch.randn(batch, int(cfg.audio.n_mels), 16, device=device)
    f0 = torch.full((batch, frames), 220.0, dtype=torch.float32, device=device)
    voicing = torch.ones(batch, frames, dtype=torch.float32, device=device)
    hop = int(cfg.audio.hop_length)
    noise = torch.randn(batch, frames * hop, device=device)
    ref_spk_raw = torch.randn(batch, 192, device=device)
    return {"phn": phn, "dur": dur, "pitch": pitch, "ref_mel": ref_mel,
            "ref_spk_raw": ref_spk_raw, "f0": f0, "voicing": voicing, "noise": noise}


@torch.inference_mode()
def profile_once(cfg, frames: int = 64, batch: int = 1, warmup: int = 0,
                 iters: int = 1, device="cpu", measure_vocoder: bool = True,
                 ckpt=None):
    """分阶段计时，返回 JSON-able dict（供 smoke 门与 CLI 共用）。"""
    import torch as _torch
    dev = torch.device(device)
    frames = max(4, int(frames))
    model = SVSSystem(cfg).to(dev).eval()
    if ckpt:
        payload = _torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = payload.get("model", payload) if isinstance(payload, dict) else payload
        model.load_state_dict(sd, strict=False)
    inp = make_inputs(cfg, frames, batch, dev)
    names = ["score_encoder", "lyric_entry", "acoustic_decoder", "controls",
             "vocoder", "total"]
    times = {n: [] for n in names}
    hop = int(cfg.audio.hop_length)

    for it in range(int(warmup) + int(iters)):
        rec = {}
        t0 = time.perf_counter()
        score = model.score_encoder.forward_200(
            inp["phn"], inp["dur"], inp["pitch"], target_frames=frames)
        _sync(dev); t1 = time.perf_counter()
        content = model.lyric_entry.infer(score["frame_hidden"])
        _sync(dev); t2 = time.perf_counter()
        spk = model.speaker_embedding(ref_mel=inp["ref_mel"], ref_spk_raw=inp["ref_spk_raw"])
        compiled = model.decoder.compile_singer(spk)
        out = model.decoder.forward_200(
            content, inp["f0"], inp["voicing"], spk, compiled_singer=compiled)
        _sync(dev); t3 = time.perf_counter()
        cd = apply_controls(
            mel_db=out["acoustic"], f0=inp["f0"], voicing=inp["voicing"],
            frame_rate=float(getattr(cfg.model, "high_rate", 200)),
            energy=0.2, brightness=0.1, formant=0.0, vibrato=0.1, breathiness=0.0)
        _sync(dev); t4 = time.perf_counter()
        if measure_vocoder:
            model.vocoder.infer_block(cd["mel_db"], cd["f0"], inp["voicing"],
                                      noise=inp["noise"])
        _sync(dev); t5 = time.perf_counter()
        rec = {
            "score_encoder": (t1 - t0) * 1000.0,
            "lyric_entry": (t2 - t1) * 1000.0,
            "acoustic_decoder": (t3 - t2) * 1000.0,
            "controls": (t4 - t3) * 1000.0,
            "vocoder": (t5 - t4) * 1000.0,
        }
        rec["total"] = sum(rec.values())
        if it >= int(warmup):
            for n in names:
                times[n].append(rec[n])

    stages = {n: {"mean_ms": round(sum(v) / max(1, len(v)), 4),
                  "p50_ms": round(_pct(v, 50), 4),
                  "p95_ms": round(_pct(v, 95), 4),
                  "p99_ms": round(_pct(v, 99), 4)} for n, v in times.items()}
    mfr = float(getattr(getattr(cfg, "data", None), "mel_frame_rate", 200.0) or 200.0)
    audio_sec = frames / mfr
    total_p50 = stages["total"]["p50_ms"]
    rss_mb = _peak_rss_mb()
    gpu_mb = 0.0
    if dev.type == "cuda":
        gpu_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)
    return {
        "config": getattr(cfg, "_name", "cfg"),
        "device": str(dev),
        "batch": int(batch),
        "frames": int(frames),
        "seconds": round(audio_sec, 4),
        "stages": stages,
        "rtf_p50": round((total_p50 / 1000.0) / max(audio_sec, 1e-8), 5),
        "peak_rss_mb": round(rss_mb, 1),
        "peak_gpu_mb": round(gpu_mb, 1),
        "params": {
            "total": sum(p.numel() for p in model.parameters()),
            "score_encoder": sum(p.numel() for p in model.score_encoder.parameters()),
            "decoder": sum(p.numel() for p in model.decoder.parameters()),
            "vocoder": sum(p.numel() for p in model.vocoder.parameters()),
        },
        "note": "合成输入上的阶段计时；真实验收需在目标 GPU 与真实数据上复测",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="smoke")
    p.add_argument("--seconds", type=float, default=0.5)
    p.add_argument("--frames", type=int, default=None,
                   help="直接指定 200Hz 总帧数（覆盖 --seconds）")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--ckpt", default=None, help="可选 checkpoint（真实训练后基准随机权重无意义）")
    p.add_argument("--overrides", nargs="*", default=[])
    p.add_argument("--no-vocoder", action="store_true")
    p.add_argument("--out", "--json", dest="out", default=None)
    args = p.parse_args()
    cfg = load_config(resolve_config_path(args.config), args.overrides)
    setattr(cfg, "_name", args.config)
    # vae_sifigan 需要 config/vae_stats.json 注入（否则 decoder 按 0/1 构造，dB 域错配）
    from svs.utils.vae_stats import inject_vae_stats
    if str(getattr(cfg.vocoder, "arch", "")) == "vae_sifigan":
        inject_vae_stats(cfg, required=False, context="bench_runtime")
    frames = args.frames if args.frames is not None else max(4, int(round(args.seconds * 200)))
    rep = profile_once(cfg, frames=frames, batch=args.batch, warmup=args.warmup,
                       iters=args.iters, device=args.device,
                       measure_vocoder=not args.no_vocoder, ckpt=args.ckpt)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=2, ensure_ascii=False)
        print(f"[bench] -> {args.out}")


if __name__ == "__main__":
    main()
