#!/usr/bin/env python3
"""SVS Control Benchmark（专家建议 2026-12-16）：引擎行为的结构化验收。

与 114+ 软件回归门不同，本脚本面向「用户指令是否被确定性执行」：
  1) 硬约束：总波形长度守恒；参数零位逐位恒等；固定 seed 逐位一致；
     Strict F0 与谱面逐位一致；NaN/Inf=0。
  2) 编辑局部性：单音素时长编辑（总长不变）后，非编辑区 mel 差异占比
     L_local = Σ_{t∉Ω_r}|ΔM_t| / (Σ_t|ΔM_t|+ε)。
  3) 旋钮响应矩阵：五旋钮 ±0.5 有限差分对 5 个声学代理的响应（JSON 输出）。
默认使用 config/smoke 的小模型（无需 80MB VAE 权重，CPU 秒级）；真实训练后
用 --config base --ckpt ... 在同一脚本上评估，报告中的数值才是验收证据。

运行： python scripts/12_control_benchmark.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from svs.config import load_config, resolve_config_path
from svs.data.dataset import SVSDataset, collate
from svs.models.svs_system import SVSSystem
from svs.models.score_encoder import limit_f0_residual, F0_MODE_CENTS


def _vibrato_amp_cents(f0_hz: np.ndarray, frame_rate: float = 200.0,
                       rate_hz: float = 5.5) -> float:
    """5.5Hz 带内 sin/cos 投影幅度（cents），排除静态 F0 偏移的影响。"""
    f = np.asarray(f0_hz, dtype=np.float64).reshape(-1)
    v = f[f > 0]
    if v.size < 16:
        return 0.0
    cents = 1200.0 * np.log2(v / np.median(v))
    t = np.arange(cents.size) / float(frame_rate)
    design = np.stack([np.sin(2 * np.pi * rate_hz * t), np.cos(2 * np.pi * rate_hz * t)], 1)
    coef, *_ = np.linalg.lstsq(design, cents - cents.mean(), rcond=None)
    return float(np.hypot(coef[0], coef[1]))


def _proxies(mel_db: np.ndarray, f0_hz: np.ndarray | None = None,
             ctrl_val: float = 0.0):
    """mel [D,T] dB -> 声学代理（能量/亮度/共振峰质心/颤音幅度/气声控制量）。"""
    p = np.power(10.0, np.clip(mel_db, -200, 50) / 10.0)
    total = p.sum() + 1e-12
    D = mel_db.shape[0]
    energy_db = float(mel_db.mean())
    brightness = float(p[D // 2:].sum() / total)
    bins = np.arange(D)[:, None]
    formant = float((p * bins).sum() / total)
    vib = _vibrato_amp_cents(f0_hz) if f0_hz is not None else 0.0
    return {"energy_db": energy_db, "brightness": brightness,
            "formant": formant, "vibrato_cents": vib, "breathiness_ctrl": float(ctrl_val)}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="smoke")
    p.add_argument("--ckpt", default=None, help="可选模型 checkpoint（真实训练后验收用）")
    p.add_argument("--overrides", nargs="*", default=[])
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    cfg = load_config(resolve_config_path(args.config), args.overrides)
    # 脚本缺口修复（2026-12-16）：12 是部署验收路径（走 model.infer），vae_sifigan
    # 后端缺 VAE 常量会硬失败——与 scripts_common.build(deploy=True) 同口径：注入
    # 单一真源 config/vae_stats.json；arch=vae_sifigan 且缺常量时硬失败（required=True
    # 语义），非 VAE 后端（如 smoke 的 sifigan）告警放行。否则 --config base 直接崩，
    # 与 docstring「--config base --ckpt 复测」承诺不符。
    from svs.utils.vae_stats import inject_vae_stats
    _is_vae = str(getattr(cfg.vocoder, "arch", "")) == "vae_sifigan"
    inject_vae_stats(cfg, required=_is_vae, context="12_control_benchmark")
    # 专家建议第一版专注 24k：基准默认关闭 48k 旁路（需测 48k 时显式 --overrides highfreq.enabled=true）
    if not any(str(o).startswith("highfreq.enabled=") for o in args.overrides):
        cfg.highfreq.enabled = False
    model = SVSSystem(cfg).eval()
    if args.ckpt:
        import torch as _t
        ck = _t.load(args.ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("model", ck), strict=False)
    ds = SVSDataset(cfg=cfg, synthetic=True, n_items=1)
    item = ds[0]
    batch = collate([item], cfg)
    phn = batch["phn_id"]
    dur = batch["phn_dur"].float()
    pitch = batch["note_pitch"]
    ref = batch["ref_mel"]
    B, T200 = 1, int(round(dur.sum().item()))
    hop = int(cfg.audio.hop_length)

    neutral = {k: 0.0 for k in ("energy", "brightness", "formant", "vibrato", "breathiness")}
    captured = {}

    # 捕获实际送入声码器的 f0 / 控制参数（验证 strict F0 / 旋钮接线）
    real_block = model.vocoder.infer_block

    import functools

    @functools.wraps(real_block)
    def spy(feat, f0_200, voicing_200, **kw):
        captured["f0"] = f0_200.detach().clone()
        captured["kw"] = kw
        return real_block(feat, f0_200, voicing_200, **kw)

    model.vocoder.infer_block = spy

    _v2 = str(getattr(model, "speaker_route", "legacy")) == "pretrained_external"

    def run(controls=None, strict=False, dur_=dur, pitch_=pitch):
        captured.clear()
        if _v2:
            # V2 身份路线：部署批次走 ref_spk_raw [B,192]（合成数据已含确定性向量）
            wav, ac = model.infer(phn, dur_, pitch_, None, seed=args.seed,
                                  controls=controls, strict_pitch=strict,
                                  f0_mode="strict" if strict else None,
                                  ref_spk_raw=batch["ref_spk_raw"])
        else:
            wav, ac = model.infer(phn, dur_, pitch_, ref, seed=args.seed,
                                  controls=controls, strict_pitch=strict,
                                  f0_mode="strict" if strict else None)
        return wav, ac, captured.get("f0")

    wav0, ac0, f0_0 = run(controls=None)
    base_kw = dict(captured.get("kw", {}))
    wavN, acN, _ = run(controls=neutral)
    wav1, ac1, _ = run(controls=None)
    wavS, acS, f0S = run(controls=None, strict=True)

    strict_err_cents = None
    if f0S is not None:
        score = model.score_encoder.forward_200(phn, dur, pitch)
        base = torch.where(score["pitch_frames"] > 0,
                           440.0 * 2.0 ** ((score["pitch_frames"] - 69.0) / 12.0),
                           torch.zeros_like(score["pitch_frames"]))
        assert f0S.shape == base.shape, (f0S.shape, base.shape)
        err = (1200.0 * torch.log2((f0S / base.clamp_min(1e-6)).clamp_min(1e-6)))
        err = err[base > 0]
        strict_err_cents = float(err.abs().max().item()) if err.numel() else 0.0

    # 编辑局部性：手机 1 缩短 6 帧（30ms），手机 2 加长 6 帧保持总长不变
    dur_ed = dur.clone()
    if dur_ed.shape[1] >= 3 and dur_ed[0, 1].item() > 8 and dur_ed[0, 2].item() > 1:
        dur_ed[0, 1] -= 6.0
        dur_ed[0, 2] += 6.0
    _, acE, _ = run(controls=None, dur_=dur_ed)
    dM = (acE - ac0).abs()
    start1 = int(round(dur[0, :1].sum().item())) if dur.shape[1] > 1 else 0
    end_edit = int(round(dur[0, :2].sum().item())) if dur.shape[1] > 2 else T200
    radius = 4
    Tuse = min(dM.shape[-1], ac0.shape[-1])
    mask_edit = torch.zeros(Tuse, dtype=torch.bool)
    mask_edit[max(0, start1 - radius): min(Tuse, end_edit + radius)] = True
    if dM.shape[-1] == Tuse:
        tot = float(dM.sum().item()) + 1e-8
        local = float(dM[..., ~mask_edit].sum().item()) / tot
    else:
        local = None

    # 响应矩阵（±0.5 有限差分）
    proxies = ["energy_db", "brightness", "formant", "vibrato_cents", "breathiness_ctrl"]
    matrix = {}
    def ctrl_proxy(kw):
        if "breathiness" in kw and not torch.is_tensor(kw["breathiness"]):
            return float(kw["breathiness"])
        if "noise_scale" in kw:
            v = kw["noise_scale"]
            return float(v) if not torch.is_tensor(v) else float(v.abs().mean().item())
        return 1.0
    base_p = _proxies(ac0[0].cpu().numpy(), f0_0[0].cpu().numpy() if f0_0 is not None else None,
                      ctrl_proxy(base_kw))
    for knob in neutral:
        vals = {}
        for sign in (+1, -1):
            wavK, acK, f0K = run(controls={**neutral, knob: 0.5 * sign})
            vals[sign] = _proxies(acK[0].cpu().numpy(),
                                  f0K[0].cpu().numpy() if f0K is not None else None,
                                  ctrl_proxy(captured.get("kw", {})))
        matrix[knob] = {q: round((vals[1][q] - vals[-1][q]), 6) for q in proxies}

    model.vocoder.infer_block = real_block
    report = {
        "config": args.config,
        "note": "未训练/合成数据上的结构基线；真实训练后请用 --config base --ckpt 复测作为验收证据",
        "hard_constraints": {
            "waveform_length_samples": int(wav0.shape[-1]),
            "expected_from_mel_frames": int(ac0.shape[-1]) * hop,
            "length_error_samples": int(abs(wav0.shape[-1] - ac0.shape[-1] * hop)),
            "neutral_identity_acoustic_maxdiff": float((acN - ac0).abs().max().item()),
            "neutral_identity_wav_maxdiff": float((wavN - wav0).abs().max().item()),
            "deterministic_seed_maxdiff": float((wav1 - wav0).abs().max().item()),
            "strict_f0_max_error_cents": strict_err_cents,
            "nan_inf_count": int((~torch.isfinite(wav0)).sum().item()),
        },
        "edit_locality": {
            "metric": "L_local = sum_outside|dM| / sum_all|dM|",
            "edit": "phone1 -6 frames, phone2 +6 frames (total length unchanged)",
            "context_radius_frames": radius,
            "value": None if local is None else round(local, 4),
        },
        "control_response_matrix_delta_at_0.5": matrix,
        "proxies_baseline": {k: round(v, 6) for k, v in base_p.items()},
        "pass_hard_constraints": bool(
            abs(wav0.shape[-1] - ac0.shape[-1] * hop) == 0
            and (wavN - wav0).abs().max().item() == 0.0
            and (wav1 - wav0).abs().max().item() == 0.0
            and torch.isfinite(wav0).all().item()
            and (strict_err_cents is not None and strict_err_cents <= 1e-3)
        ),
    }
    out = args.out or os.path.join(ROOT, "outputs", "control_benchmark.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[benchmark] -> {out}")
    sys.exit(0 if report["pass_hard_constraints"] else 1)


if __name__ == "__main__":
    main()
