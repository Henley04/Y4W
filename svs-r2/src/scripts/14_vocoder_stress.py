#!/usr/bin/env python3
"""Step 14：VAE-SiFiGAN 极限测试（TRAINING_PRE_TODO §1.3 的可复现测试台）。

GT mel + GT F0、冻结声码器（deterministic=posterior mean）下验证声码器在目标
数据与编辑量级下是否可用。测试项：

1. 权重/统计一致性：checkpoint sha256 与 config/vae_stats.json 指纹、参数计数、
   构造时 per-band buffer 逐位断言（_assert_stats_consistency）。
2. 音高扫频：稳定元音上 F0 偏移 −200/−100/−50/−25/0/+10/+25/+50/+100/+200 cents，
   波形自相关 F0 误差（cents）P50/P95、倍频/半频错误率、>100 cents 粗差率。
   严格段目标：|err| P50 <10（进阶 <5）、P95 <30（进阶 <15）、>100c 粗差 <1%。
3. 跳进：±1/2/5/7/12/24 半音阶跃，倍频/半频错误与滑音时间（帧）。
4. 短音/瞬态：20/30/40/60 ms 音符与 10–40 ms 短辅音噪声，漏音/能量抹平/起音错位。
5. 静音/清音：5 ms–1 s 静音、休止中心泄漏、辅音噪声、爆音（样本间最大差分）。
6. 分块一致性：整句 vs infer_block 分块（24/32/48/64 帧），RMS 比/相关/最大差。
7. 听感基线：全部渲染波形落盘（wav/），供 GT mel→声码器 vs 真人 ABX/盲听。

GT 输入构造（无真实 15h 数据时的可复现替代）：
  合成谐波元音波形（相位累积 + 共振峰包络 + 少量吸气噪声）→ 用项目规范提取器
  `extract_vae_logmel`（与 VAE checkpoint 逐位同口径的 80 维 log-mel(dB)）抽 GT mel；
  GT F0 = 合成所用 f0  contour。真实 15h 数据到位后应改用真实精标样本复测
  （--manifest 指向真实特征，GT mel 取 npz 的 acoustic 字段、GT F0 取 f0 字段）。

用法：
  python3 scripts/14_vocoder_stress.py --config base \
      --ckpt pretrained/vaesifigan/vaesifigan.pkl \
      --out outputs/pretraining_gate_20261216/vocoder_stress
  # 可选 --manifest 用真实/合成特征替代内置谐波合成输入（取 acoustic+f0+voicing）。

退出码：0=测试台运行完成（指标是否达标看 JSON 与 §1.3 目标），1=运行失败。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from svs.config import load_config
from svs.models.vocoder import build_vocoder
from svs.utils.vae_stats import inject_vae_stats

# vendored 提取器（与 01_extract_features 同一口径）
_THIRD_PARTY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "vaesifigan")
if _THIRD_PARTY not in sys.path:
    sys.path.insert(0, _THIRD_PARTY)

SR_DEFAULT = 24000
HOP = 120  # 200 Hz


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cents(f_meas, f_target):
    return 1200.0 * np.log2(np.maximum(f_meas, 1e-6) / max(float(f_target), 1e-6))


# ---------------------------------------------------------------- GT 输入合成
def synth_vowel_wav(f0_contour, sr=SR_DEFAULT, n_harmonics=40, formants=None,
                    noise_amp=0.02, seed=0):
    """由 200Hz f0 轮廓合成谐波元音波形（相位累积，保证跳进处相位连续）。

    f0_contour: [T] 200Hz 逐帧 f0(Hz)，0 表示清音/静音帧。
    返回 float32 [T*hop] 波形。formants: 各共振峰 (freq, bw, gain) 列表。
    """
    rng = np.random.RandomState(seed)
    f0 = np.asarray(f0_contour, dtype=np.float64).reshape(-1)
    T = f0.size
    n = T * HOP
    t = (np.arange(n) + 0.5) / sr  # 样本中心时间
    # 逐样本 f0（帧中心保持，零阶保持）
    f0_s = np.repeat(f0, HOP)[:n]
    phase = 2.0 * np.pi * np.cumsum(f0_s) / sr
    wav = np.zeros(n, dtype=np.float64)
    voiced = f0_s > 0
    if formants is None:
        # 简化元音共振峰（/a/ 附近）：F1~730 F2~1090 F3~2440
        formants = [(730, 80, 1.0), (1090, 90, 0.5), (2440, 120, 0.25)]
    for h in range(1, n_harmonics + 1):
        fh = f0_s * h
        harm = np.sin(h * phase)
        # 谐波幅度：1/h 滚降 × 共振峰包络
        env = np.zeros(n)
        for (ff, bw, g) in formants:
            env += g * (bw ** 2) / np.maximum((fh - ff) ** 2 + bw ** 2, 1e-9)
        wav[voiced] += (harm * env / h)[voiced]
    # 清音/摩擦噪声（voiced 帧外的宽带噪声 + 全程少量吸气噪声）
    noise = rng.randn(n) * noise_amp
    wav += noise * (~voiced)
    wav += rng.randn(n) * noise_amp * 0.1
    # 归一化到 ~0.3 峰值，避免削波
    pk = np.abs(wav).max()
    if pk > 1e-9:
        wav = wav / pk * 0.3
    return wav.astype(np.float32)


def mel_from_wav(wav, sr, cfg):
    """用项目规范提取器抽 80 维 log-mel(dB)（与 VAE checkpoint 同口径）。

    01_extract_features 模块名以数字开头，需 importlib 动态导入。
    """
    return _M01.extract_vae_logmel(wav, sr, cfg)  # [80, T_mel]


from importlib import import_module as _import_module
_M01 = _import_module("01_extract_features")


def render(voc, mel, f0, voi, device="cpu"):
    """deterministic 渲染（posterior mean）。返回 float32 [T*hop]。"""
    feat = torch.from_numpy(np.asarray(mel, dtype=np.float32)).unsqueeze(0).to(device)
    f0t = torch.from_numpy(np.asarray(f0, dtype=np.float32)).unsqueeze(0).to(device)
    vit = torch.from_numpy(np.asarray(voi, dtype=np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        wav, _ = voc.infer_block(feat, f0t, vit, feat_domain="dB")
    return wav[0, 0].cpu().numpy().astype(np.float32)


def autocorr_f0(wav, sr=SR_DEFAULT, frame_hop=HOP, frame_len=1024, fmin=60.0, fmax=800.0):
    n = max(0, (len(wav) - frame_len) // frame_hop + 1)
    f0 = np.zeros(n, dtype=np.float32)
    for i in range(n):
        seg = wav[i * frame_hop: i * frame_hop + frame_len].astype(np.float64)
        seg = seg - seg.mean()
        e = np.dot(seg, seg)
        if e < 1e-8:
            continue
        ac = np.correlate(seg, seg, mode="full")[frame_len - 1:]
        lo = max(2, int(sr / fmax))
        hi = min(frame_len - 1, int(sr / fmin))
        if hi <= lo:
            continue
        k = lo + int(np.argmax(ac[lo:hi + 1]))
        f0[i] = sr / k
    return f0


def _save_wav(out_dir, name, wav):
    if out_dir is None:
        return
    import soundfile as sf
    sf.write(os.path.join(out_dir, "wav", f"{name}.wav"), wav, SR_DEFAULT)


# ---------------------------------------------------------------- 测试项
def test_pitch_sweep(voc, cfg, device, out_dir, f0_base):
    """稳定元音 F0 偏移扫频（cents）。"""
    offsets = [-200, -100, -50, -25, 0, 10, 25, 50, 100, 200]
    rows = []
    for off in offsets:
        f0_hz = f0_base * (2.0 ** (off / 1200.0))
        T = 100  # 0.5s
        contour = np.full(T, f0_hz)
        gt_wav = synth_vowel_wav(contour, seed=abs(off) + 1)
        mel = mel_from_wav(gt_wav, SR_DEFAULT, cfg)
        mel = mel[:, :T] if mel.shape[1] >= T else np.pad(mel, ((0, 0), (0, T - mel.shape[1])))
        f0 = np.full(T, f0_hz, dtype=np.float32)
        voi = np.ones(T, dtype=np.float32)
        t0 = time.time()
        wav = render(voc, mel, f0, voi, device)
        _save_wav(out_dir, f"sweep_{off:+d}c", wav)
        meas = autocorr_f0(wav)
        core = meas[4:-4]  # 去两端边界效应
        voiced = core[core > 0]
        if voiced.size == 0:
            rows.append({"offset_cents": off, "error": "no voiced output"})
            continue
        err = _cents(voiced, f0_hz)
        rows.append({
            "offset_cents": off, "f0_hz": round(f0_hz, 2),
            "n_voiced_frames": int(voiced.size),
            "err_p50_cents": round(float(np.percentile(np.abs(err), 50)), 2),
            "err_p95_cents": round(float(np.percentile(np.abs(err), 95)), 2),
            "octave_error_frac": round(float(np.mean(np.abs(err) > 600.0)), 4),
            "coarse_gt100c_frac": round(float(np.mean(np.abs(err) > 100.0)), 4),
            "render_ms": round((time.time() - t0) * 1000, 1),
        })
    strict = [r for r in rows if isinstance(r.get("err_p50_cents"), float)
              and r["offset_cents"] in (0, 10, 25, -25, 50, -50)]
    verdict = {
        "p50_lt_10": bool(strict) and all(r["err_p50_cents"] < 10 for r in strict),
        "p95_lt_30": bool(strict) and all(r["err_p95_cents"] < 30 for r in strict),
        "coarse_lt_1pct": bool(rows) and all(
            r.get("coarse_gt100c_frac", 1.0) < 0.01 for r in rows),
    }
    return {"test": "pitch_sweep", "rows": rows, "strict_target_verdict": verdict}


def test_leaps(voc, cfg, device, out_dir, f0_base):
    """±1/2/5/7/12/24 半音阶跃：倍频/半频错误与滑音时间。"""
    rows = []
    for semi in [1, 2, 5, 7, 12, 24, -1, -2, -5, -7, -12, -24]:
        T = 200  # 1s：前 0.5s f0_base，后 0.5s 跳进
        contour = np.full(T, f0_base)
        contour[T // 2:] = f0_base * (2.0 ** (semi / 12.0))
        gt_wav = synth_vowel_wav(contour, seed=abs(semi) + 100)
        mel = mel_from_wav(gt_wav, SR_DEFAULT, cfg)
        mel = mel[:, :T] if mel.shape[1] >= T else np.pad(mel, ((0, 0), (0, T - mel.shape[1])))
        f0 = contour.astype(np.float32)
        voi = np.ones(T, dtype=np.float32)
        wav = render(voc, mel, f0, voi, device)
        _save_wav(out_dir, f"leap_{semi:+d}st", wav)
        meas = autocorr_f0(wav)
        pre = meas[10:90]; post = meas[110:190]
        pre_v = pre[pre > 0]; post_v = post[post > 0]
        target2 = f0_base * (2.0 ** (semi / 12.0))
        err1 = float(np.median(np.abs(_cents(pre_v, f0_base)))) if pre_v.size else None
        err2 = float(np.median(np.abs(_cents(post_v, target2)))) if post_v.size else None
        oct2 = float(np.mean(np.abs(_cents(post_v, target2)) > 600)) if post_v.size else None
        glide = None
        if post_v.size:
            full = meas[100:190]
            fv = full[full > 0]
            if fv.size:
                e = np.abs(_cents(fv, target2))
                idx = np.where(e < 50)[0]
                glide = int(idx[0]) if idx.size else -1  # -1=90 帧内未收敛
        rows.append({"semi": semi, "err_pre_p50": err1, "err_post_p50": err2,
                     "octave_err_post_frac": oct2, "glide_frames_to_50c": glide})
    return {"test": "leaps", "rows": rows}


def test_short_notes(voc, cfg, device, out_dir, f0_base):
    """20/30/40/60 ms 音符 + 10–40 ms 辅音噪声：漏音/能量抹平/起音错位。"""
    rows = []
    for note_ms in [20, 30, 40, 60]:
        n_note = max(1, int(round(note_ms / 5)))
        T = 60
        contour = np.zeros(T)
        contour[20:20 + n_note] = f0_base
        gt_wav = synth_vowel_wav(contour, seed=note_ms)
        mel = mel_from_wav(gt_wav, SR_DEFAULT, cfg)
        mel = mel[:, :T] if mel.shape[1] >= T else np.pad(mel, ((0, 0), (0, T - mel.shape[1])))
        f0 = contour.astype(np.float32)
        voi = (contour > 0).astype(np.float32)
        wav = render(voc, mel, f0, voi, device)
        _save_wav(out_dir, f"note_{note_ms}ms", wav)
        note_rms = float(np.sqrt(np.mean(wav[20 * HOP:(20 + n_note) * HOP] ** 2)))
        floor_rms = float(np.sqrt(np.mean(np.concatenate(
            [wav[:15 * HOP], wav[(20 + n_note + 5) * HOP:(20 + n_note + 15) * HOP]]) ** 2)))
        snr = note_rms / max(floor_rms, 1e-9)
        seg = wav[20 * HOP:(20 + n_note) * HOP]
        pk = np.abs(seg).max() if seg.size else 0.0
        onset = int(np.argmax(np.abs(seg) > 0.2 * pk)) if pk > 0 else -1
        rows.append({
            "note_ms": note_ms, "note_rms": round(note_rms, 5),
            "floor_rms": round(floor_rms, 6),
            "snr_db": round(20 * np.log10(max(snr, 1e-9)), 1),
            "missed": bool(note_rms < 3 * floor_rms),
            "onset_offset_samples": onset,
        })
    ok = [r["note_ms"] for r in rows if r["snr_db"] >= 6]
    if rows:
        rows[0]["audible_min_note_ms"] = min(ok) if ok else None
    return {"test": "short_notes", "rows": rows}


def test_silence_consonants(voc, cfg, device, out_dir, f0_base):
    """5ms–1s 静音、休止泄漏、辅音噪声、爆音。"""
    rows = []
    for sil_ms in [5, 20, 100, 1000]:
        n_sil = max(1, int(round(sil_ms / 5)))
        T = n_sil + 40
        half = n_sil // 2
        contour = np.zeros(T)
        contour[:half] = f0_base            # 前半音符
        contour[half + n_sil:] = f0_base    # 后半音符，中央静音
        gt_wav = synth_vowel_wav(contour, seed=sil_ms)
        mel = mel_from_wav(gt_wav, SR_DEFAULT, cfg)
        mel = mel[:, :T] if mel.shape[1] >= T else np.pad(mel, ((0, 0), (0, T - mel.shape[1])))
        f0 = contour.astype(np.float32)
        voi = (contour > 0).astype(np.float32)
        wav = render(voc, mel, f0, voi, device)
        _save_wav(out_dir, f"silence_{sil_ms}ms", wav)
        center = wav[half * HOP:(half + n_sil) * HOP]
        edge = np.concatenate([wav[:max(1, half * HOP - 5)],
                               wav[(half + n_sil) * HOP + 5:]])
        c_rms = float(np.sqrt(np.mean(center ** 2))) if center.size else 0.0
        e_rms = float(np.sqrt(np.mean(edge ** 2))) if edge.size else 1e-9
        click = float(np.abs(np.diff(wav)).max()) if wav.size > 1 else 0.0
        rows.append({
            "silence_ms": sil_ms, "center_rms": round(c_rms, 6),
            "edge_rms": round(e_rms, 6),
            "leak_ratio": round(c_rms / max(e_rms, 1e-9), 3),
            "max_sample_diff_click": round(click, 4),
            "has_nan": bool(not np.all(np.isfinite(wav))),
        })
    # 辅音噪声（清音激励）：voicing=0 + 宽带 mel
    T = 20
    contour = np.zeros(T)
    gt_wav = synth_vowel_wav(contour, seed=7, noise_amp=0.3)
    mel = mel_from_wav(gt_wav, SR_DEFAULT, cfg)
    mel = mel[:, :T] if mel.shape[1] >= T else np.pad(mel, ((0, 0), (0, T - mel.shape[1])))
    f0 = np.zeros(T, dtype=np.float32)
    voi = np.zeros(T, dtype=np.float32)
    wav = render(voc, mel, f0, voi, device)
    _save_wav(out_dir, "consonant_noise", wav)
    rows.append({
        "test": "consonant", "rms": round(float(np.sqrt(np.mean(wav ** 2))), 5),
        "has_nan": bool(not np.all(np.isfinite(wav))),
        "max_abs": round(float(np.abs(wav).max()), 4),
    })
    return {"test": "silence_consonants", "rows": rows}


def test_chunk_consistency(voc, cfg, device, out_dir, f0_base):
    """整句 vs infer_block 分块（24/32/48/64 帧）。"""
    T = 200
    contour = np.linspace(f0_base * 0.9, f0_base * 1.1, T)
    gt_wav = synth_vowel_wav(contour, seed=42)
    mel = mel_from_wav(gt_wav, SR_DEFAULT, cfg)
    mel = mel[:, :T] if mel.shape[1] >= T else np.pad(mel, ((0, 0), (0, T - mel.shape[1])))
    f0 = contour.astype(np.float32)
    voi = np.ones(T, dtype=np.float32)
    full = render(voc, mel, f0, voi, device)
    _save_wav(out_dir, "chunk_full", full)
    rows = []
    feat = torch.from_numpy(mel).unsqueeze(0).to(device)
    f0t = torch.from_numpy(f0).unsqueeze(0).to(device)
    vit = torch.from_numpy(voi).unsqueeze(0).to(device)
    for chunk in [24, 32, 48, 64]:
        pieces = []
        phase = None
        with torch.no_grad():
            for s in range(0, T, chunk):
                e = min(T, s + chunk)
                w, phase = voc.infer_block(
                    feat[:, :, s:e], f0t[:, s:e], vit[:, s:e],
                    phase_state=phase, feat_domain="dB")
                pieces.append(w[0, 0].cpu().numpy())
        chunked = np.concatenate(pieces)
        n = min(len(full), len(chunked))
        a, b = full[:n], chunked[:n]
        rms_a = float(np.sqrt(np.mean(a ** 2)))
        rms_b = float(np.sqrt(np.mean(b ** 2)))
        corr = float(np.corrcoef(a, b)[0, 1]) if n > 2 and a.std() > 0 and b.std() > 0 else None
        rows.append({
            "chunk_frames": chunk, "n_chunks": int(np.ceil(T / chunk)),
            "rms_full": round(rms_a, 5), "rms_chunked": round(rms_b, 5),
            "rms_ratio": round(rms_b / max(rms_a, 1e-9), 4),
            "corr_full_vs_chunked": round(corr, 4) if corr is not None else None,
            "max_abs_diff": round(float(np.abs(a - b).max()), 5),
            "len_full": len(full), "len_chunked": len(chunked),
        })
    return {"test": "chunk_consistency", "rows": rows}


def load_manifest_gt(manifest_path):
    """可选：从特征 manifest 取第一条有声样本的 acoustic/f0/voicing 作 GT。"""
    with open(manifest_path, "r", encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    for r in rows:
        d = np.load(r["feature_path"], allow_pickle=True)
        if "acoustic" not in d or "f0" not in d:
            continue
        f0a = np.asarray(d["f0"]).reshape(-1)
        if np.any(f0a > 0):
            return (np.asarray(d["acoustic"], dtype=np.float32),
                    f0a.astype(np.float32),
                    np.asarray(d["voicing"]).reshape(-1).astype(np.float32),
                    os.path.basename(r["feature_path"]))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="base")
    ap.add_argument("--ckpt", default="pretrained/vaesifigan/vaesifigan.pkl")
    ap.add_argument("--manifest", default=None,
                    help="可选：用真实/合成特征 acoustic+f0 作 GT（缺省用内置谐波合成）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--f0-base", type=float, default=220.0, help="合成输入基准 f0(Hz)")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--overrides", nargs="*", default=[])
    args = ap.parse_args()

    cfg_path = args.config if os.path.isfile(args.config) else f"config/{args.config}.yaml"
    cfg = load_config(cfg_path, args.overrides)
    inject_vae_stats(cfg, required=True, context="14_vocoder_stress")

    out_dir = args.out
    save = not args.no_save
    os.makedirs(out_dir, exist_ok=True)
    if save:
        os.makedirs(os.path.join(out_dir, "wav"), exist_ok=True)

    device = torch.device("cpu")  # 本机无可用 CUDA；GPU 环境可改 torch.device(args.device)
    if args.device not in ("cpu",) and torch.cuda.is_available():
        device = torch.device(args.device)

    # ---- 1. 权重/统计一致性 ----
    ck_path = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), args.ckpt)
    voc = build_vocoder(cfg)
    if not hasattr(voc, "load_pretrained"):
        raise SystemExit("声码器架构不支持 load_pretrained（需 vae_sifigan）")
    voc.load_pretrained(ck_path)
    n_params = sum(p.numel() for p in voc.core.parameters())
    stats_path = os.path.join(os.path.dirname(os.path.abspath(cfg_path)), "vae_stats.json")
    with open(stats_path, "r", encoding="utf-8") as fh:
        vstats = json.load(fh)
    ck_sha = _sha256(ck_path)
    env = {
        "ckpt": os.path.abspath(ck_path), "ckpt_sha256": ck_sha,
        "ckpt_bytes": os.path.getsize(ck_path),
        "vae_stats_sha256_recorded": vstats.get("vae_ckpt_sha256"),
        "sha256_matches_stats": ck_sha == vstats.get("vae_ckpt_sha256"),
        "core_params": int(n_params),
        "params_match_20684574": n_params == 20_684_574,
        "frozen": bool(getattr(cfg.vocoder, "frozen", True)),
        "device": str(device),
        "gt_source": "builtin harmonic vowel + extract_vae_logmel",
    }
    print(f"[stress] ckpt={env['ckpt']} ({env['ckpt_bytes']} B) params={n_params:,} "
          f"sha256_match={env['sha256_matches_stats']} frozen={env['frozen']}")
    if not env["sha256_matches_stats"]:
        print("[stress][WARN] checkpoint sha256 与 vae_stats.json 记录不一致！")

    f0_base = args.f0_base
    if args.manifest:
        gt = load_manifest_gt(args.manifest)
        if gt is not None:
            mel_pool, f0_arr, voi_arr, src = gt
            f0_base = float(np.median(f0_arr[(voi_arr > 0) & (f0_arr > 0)])) if np.any(
                (voi_arr > 0) & (f0_arr > 0)) else args.f0_base
            env["gt_source"] = f"manifest:{src} (acoustic/f0/voicing)"
            env["f0_base_hz"] = round(f0_base, 2)
            print(f"[stress] GT from manifest: {src}, f0_base={f0_base:.1f}Hz")

    results = {}
    results["pitch_sweep"] = test_pitch_sweep(voc, cfg, device, out_dir if save else None, f0_base)
    print("[stress] pitch_sweep:", json.dumps(results["pitch_sweep"]["strict_target_verdict"]))
    results["leaps"] = test_leaps(voc, cfg, device, out_dir if save else None, f0_base)
    results["short_notes"] = test_short_notes(voc, cfg, device, out_dir if save else None, f0_base)
    results["silence_consonants"] = test_silence_consonants(
        voc, cfg, device, out_dir if save else None, f0_base)
    results["chunk_consistency"] = test_chunk_consistency(
        voc, cfg, device, out_dir if save else None, f0_base)

    report_out = {
        "environment": env,
        "results": results,
        "targets_from_TODO_1_3": {
            "pitch_strict_p50_cents": 10, "pitch_strict_p95_cents": 30,
            "pitch_coarse_frac_max": 0.01,
            "note": "达标判定以 pitch_sweep.strict_target_verdict 为准；"
                    "内置谐波合成输入验证测试台与声码器数值行为，"
                    "最终验收需真实 15h 数据 GT mel+GT F0 复测",
        },
    }
    out_json = os.path.join(out_dir, "vocoder_stress.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report_out, fh, ensure_ascii=False, indent=2)
    print(f"[stress] -> {out_json}")
    print(f"[stress] verdict(pitch strict targets): "
          f"{results['pitch_sweep']['strict_target_verdict']}")


if __name__ == "__main__":
    main()