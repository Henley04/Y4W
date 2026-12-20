#!/usr/bin/env python3
"""身份编码器后端审计门（方案 E2-02-A/B/C/D 部分 + 权重 lock 校验）。

逐项执行并落盘 JSON：
  * 权重 lock / SHA256 / strict load / 架构 / 参数量 / 输出维度（E2-02-A）
  * 16 kHz Kaldi FBank 口径、dither=0、逐频带均值≈0、24/48/96 kHz 抗混叠重采样、
    拒绝 mel/短音频/静音/NaN（E2-02-B）
  * 冻结：requires_grad=False、train() 后仍 eval、BN running stats 不变、重复推理一致（E2-02-C）
  * IdentityBridge 192→256：等距几何保持、零残差初始化、首步梯度、多步更新、残差限幅、
    L2 范数、参数入 optimizer（E2-02-D）；SingingDomainAdapter 零初始化与范数限幅

用法：
  python scripts/22_validate_speaker_backend.py \
      --backend eres2netv2 --device cpu --strict \
      --output outputs/speaker_audit/eres2netv2.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from svs.config import load_config, resolve_config_path  # noqa: E402
from svs.speaker.backend import (  # noqa: E402
    BACKEND_SPECS, extract_fbank_16k, load_encoder_from_cfg,
)
from svs.speaker.config import (  # noqa: E402
    FRONTEND_VERSION, resolve_repo_path, sha256_file, validate_speaker_config,
    verify_weight_file,
)
from svs.speaker.domain_adapter import SingingDomainAdapter  # noqa: E402
from svs.speaker.frontend import resample_reference  # noqa: E402
from svs.speaker.projection import IdentityBridge  # noqa: E402


def make_wave(sr: int, sec: float = 2.0, f0: float = 220.0, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(sr * sec), dtype=np.float64) / float(sr)
    x = sum(amp / h * np.sin(2 * np.pi * f0 * h * t) for h in range(1, 4))
    return np.ascontiguousarray(x, dtype=np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", default=None, help="缺省用 config 的 speaker.backend")
    p.add_argument("--config", default="15h")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", default=None)
    p.add_argument("--strict", action="store_true", help="任一检查失败即退出码 1")
    p.add_argument("--check-weights", action="store_true", default=True)
    args = p.parse_args()

    cfg = load_config(resolve_config_path(args.config))
    spk = validate_speaker_config(cfg)
    backend = str(args.backend or spk.backend).strip().lower()
    if backend != str(spk.backend):
        if backend not in BACKEND_SPECS:
            raise SystemExit(f"[22][FATAL] 未知 backend={backend!r}（支持 {sorted(BACKEND_SPECS)}）")
        spec = BACKEND_SPECS[backend]
        cfg.speaker.backend = backend
        cfg.speaker.model.id = spec["model_id"]
        cfg.speaker.model.revision = spec["revision"]
        cfg.speaker.model.architecture = spec["architecture"]
        cfg.speaker.model.checkpoint = f"pretrained/speaker/{backend}/{spec['filename']}"
    spk = validate_speaker_config(cfg)

    checks = {}
    state = {"enc": None}

    def run(name, fn):
        try:
            detail = fn()
            checks[name] = {"ok": True, "detail": detail}
            print(f"[22][PASS] {name}: {detail}")
            return True
        except Exception as exc:
            checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(limit=3)}
            print(f"[22][FAIL] {name}: {type(exc).__name__}: {exc}")
            return False

    # ---------- E2-02-A：权重真实性 / strict 加载 ----------
    def chk_lock_file():
        lp = resolve_repo_path(spk.model.weights_lock)
        if not lp or not os.path.isfile(lp):
            raise FileNotFoundError(f"缺少权重 lock 文件: {lp}")
        with open(lp, "r", encoding="utf-8") as fh:
            lock = json.load(fh)
        if backend not in lock:
            raise KeyError(f"lock 文件缺少后端 {backend!r}")
        return {"lock": lp, "entry_keys": sorted(lock[backend].keys())}

    def chk_weight_hash():
        info = verify_weight_file(cfg, require_file=True)
        return {"checkpoint": info["path"], "sha256": info["sha256"], "bytes": info["bytes"]}

    def chk_strict_load():
        enc = load_encoder_from_cfg(cfg, device=args.device, verify=True)
        # 显式再验证：checkpoint 键集合/形状与模型完全一致（strict 语义的独立复核）
        ckpt_path = resolve_repo_path(spk.model.checkpoint)
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
            raw = raw["state_dict"]
        own = enc.net.state_dict()
        missing = [k for k in own if k not in raw]
        unexpected = [k for k in raw if k not in own]
        mismatched = [k for k in own if k in raw and tuple(raw[k].shape) != tuple(own[k].shape)]
        if missing or unexpected or mismatched:
            raise RuntimeError(
                f"strict 不匹配: missing={missing[:5]} unexpected={unexpected[:5]} shape={mismatched[:5]}")
        if type(enc.net).__name__ != str(spk.model.architecture):
            raise RuntimeError(
                f"架构不一致: class={type(enc.net).__name__} cfg={spk.model.architecture}")
        if int(enc.output_dim) != 192:
            raise RuntimeError(f"output_dim={enc.output_dim} != 192")
        state["enc"] = enc
        return {
            "class": type(enc.net).__name__,
            "params": int(sum(x.numel() for x in enc.parameters())),
            "checkpoint_tensors": len(raw),
            "output_dim": int(enc.output_dim),
            "architecture": str(spk.model.architecture),
            "revision": str(spk.model.revision),
        }

    def need_enc():
        if state["enc"] is None:
            raise RuntimeError("编码器未能加载（前置 strict_load 检查失败）")
        return state["enc"]

    def chk_frozen():
        enc = need_enc()
        bad = [n for n, x in enc.named_parameters() if x.requires_grad]
        if bad:
            raise RuntimeError(f"存在可训参数: {bad[:5]}")

        def out_shape():
            with torch.no_grad():
                feat = torch.randn(2, 100, 80)
                emb = enc.encode_features(feat)
            if tuple(emb.shape) != (2, 192):
                raise RuntimeError(f"输出形状 {tuple(emb.shape)} != (2,192)")
            if not torch.isfinite(emb).all():
                raise RuntimeError("输出含 NaN/Inf")
            nrm = emb.norm(dim=-1)
            if bool((nrm - 1.0).abs().gt(1e-4).any()):
                raise RuntimeError(f"输出未 L2 归一化: {nrm.tolist()}")
            return {"params": int(sum(x.numel() for x in enc.parameters())),
                    "out_shape": list(emb.shape), "norm": [float(x) for x in nrm]}
        return out_shape()

    def chk_eval_under_train():
        enc = need_enc()
        enc.train(True)
        if enc.training or any(m.training for m in enc.modules()):
            raise RuntimeError("调用 train() 后编码器/BatchNorm 仍被切回训练态")
        return {"training_after_train_call": False}

    def chk_bn_frozen():
        enc = need_enc()
        before = {k: v.detach().clone() for k, v in enc.net.state_dict().items()
                  if ("running_" in k) or ("num_batches_tracked" in k)}
        wav = torch.from_numpy(make_wave(16000, 1.5))
        enc.train(True)
        enc.encode_16k(wav)
        after = {k: v.detach() for k, v in enc.net.state_dict().items()
                 if ("running_" in k) or ("num_batches_tracked" in k)}
        changed = [k for k in before if not torch.equal(before[k], after[k])]
        if changed:
            raise RuntimeError(f"train() 后 BN buffer 被更新: {changed[:5]}")
        if not before:
            raise RuntimeError("模型中未找到 BN running stats（结构异常？）")
        return {"bn_buffers": len(before), "changed": 0}

    def chk_deterministic():
        enc = need_enc()
        wav = torch.from_numpy(make_wave(16000, 2.0))
        e1 = enc.encode_16k(wav)
        e2 = enc.encode_16k(wav)
        diff = float((e1 - e2).abs().max())
        if diff != 0.0:
            raise RuntimeError(f"重复推理不一致 max_abs_diff={diff}")
        return {"max_abs_diff": diff, "cosine": float(F.cosine_similarity(e1, e2).item())}

    # ---------- E2-02-B：前端特征口径 ----------
    def chk_fbank():
        wav = torch.from_numpy(make_wave(16000, 2.0))
        feat = extract_fbank_16k(wav)
        if feat.ndim != 2 or feat.shape[-1] != 80:
            raise RuntimeError(f"FBank 形状 {tuple(feat.shape)} != [T,80]")
        mean_max = float(feat.mean(dim=0).abs().max())
        if mean_max > 1e-4:
            raise RuntimeError(f"逐频带均值未归零: max={mean_max}")
        if float(spk.frontend.dither) != 0.0:
            raise RuntimeError(f"dither={spk.frontend.dither} != 0")
        if not bool(spk.frontend.mean_normalization):
            raise RuntimeError("mean_normalization 未开启")
        return {"shape": list(feat.shape), "mean_abs_max": mean_max,
                "dither": float(spk.frontend.dither), "frontend_version": FRONTEND_VERSION}

    def chk_resample():
        out = {}
        for sr in (24000, 48000, 96000):
            src = make_wave(sr, 1.0, 220.0)
            y = resample_reference(src, sr, 16000)
            if y.ndim != 1 or abs(len(y) - 16000) > 128:
                raise RuntimeError(f"{sr}->16000 输出长度异常 {len(y)}")
            spec = np.abs(np.fft.rfft(y.astype(np.float64)))
            freqs = np.fft.rfftfreq(len(y), 1.0 / 16000.0)
            peak = float(freqs[int(np.argmax(spec[1:])) + 1])
            if abs(peak - 220.0) > 5.0:
                raise RuntimeError(f"{sr}->16000 主频漂移 peak={peak:.2f}Hz")
            out[f"{sr}_to_16000"] = {"len": int(len(y)), "peak_hz": round(peak, 2)}
        return out

    def chk_rejects_invalid():
        bad_cases = {
            "mel_shape_80xT": lambda: extract_fbank_16k(torch.randn(80, 398)),
            "short_0.5s": lambda: extract_fbank_16k(torch.from_numpy(make_wave(16000, 0.5))),
            "silent": lambda: extract_fbank_16k(torch.zeros(1, 16000)),
            "nan": lambda: extract_fbank_16k(torch.tensor([[float("nan")] * 16000])),
        }
        ok = {}
        for name, fn in bad_cases.items():
            try:
                fn()
            except (ValueError, RuntimeError) as exc:
                ok[name] = str(exc)[:60]
            else:
                raise RuntimeError(f"非法输入未拒绝: {name}")
        return ok

    def chk_encode_16k():
        enc = need_enc()
        emb = enc.encode_16k(torch.from_numpy(make_wave(16000, 1.2)))
        nrm = float(emb.norm())
        if tuple(emb.shape) != (1, 192):
            raise RuntimeError(f"encode_16k 输出形状 {tuple(emb.shape)}")
        if abs(nrm - 1.0) > 1e-4:
            raise RuntimeError(f"L2 范数 {nrm}")
        return {"shape": list(emb.shape), "norm": nrm}

    # ---------- E2-02-D：桥接与域适配器 ----------
    def chk_bridge_contract():
        torch.manual_seed(1234)
        br = IdentityBridge(192, 256, rank=16, residual_limit=0.15)
        nparam = int(sum(x.numel() for x in br.parameters()))
        if nparam != 7168:
            raise RuntimeError(f"IdentityBridge 参数量 {nparam} != 7168")
        if not all(x.requires_grad for x in br.parameters()):
            raise RuntimeError("IdentityBridge 参数非可训")
        x = torch.randn(8, 192)
        e = F.normalize(x, dim=-1)
        out = br(x)
        if tuple(out.shape) != (8, 256):
            raise RuntimeError(f"输出形状 {tuple(out.shape)} != (8,256)")
        nrm = out.norm(dim=-1)
        if bool((nrm - 1.0).abs().gt(1e-4).any()):
            raise RuntimeError("输出未 L2 归一化")
        cos_in, cos_out = e.detach() @ e.detach().T, out.detach() @ out.detach().T
        geo_err = float((cos_in - cos_out).abs().max())
        if geo_err > 1e-6:
            raise RuntimeError(f"初始几何关系未保持 max|Δcos|={geo_err}")
        base, delta = br.residual(x)
        if float(delta.abs().max()) != 0.0:
            raise RuntimeError("初始残差非零（up 层应零初始化）")
        if float((out - base).abs().max()) > 1e-6:
            raise RuntimeError("零残差时输出应精确等于 Qe")
        raw = br.up(F.silu(br.down(e)))
        scaled = raw * (br.residual_limit / raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.0)
        if float(scaled.norm(dim=-1).max()) > br.residual_limit + 1e-6:
            raise RuntimeError("残差范数超过 residual_limit")
        return {"params": nparam, "geo_max_abs_diff": geo_err,
                "zero_residual": True, "residual_limit": br.residual_limit}

    def chk_bridge_training():
        torch.manual_seed(7)
        br = IdentityBridge(192, 256, rank=16, residual_limit=0.15)
        opt = torch.optim.AdamW(list(br.parameters()), lr=1e-2)
        if {id(p) for g in opt.param_groups for p in g["params"]} != {id(p) for p in br.parameters()}:
            raise RuntimeError("IdentityBridge 参数未完整进入 optimizer")
        w_up0 = br.up.weight.detach().clone()
        w_down0 = br.down.weight.detach().clone()
        max_delta_norm = 0.0
        for step in range(4):
            opt.zero_grad(set_to_none=True)
            x = torch.randn(6, 192)
            tgt = F.normalize(torch.randn(6, 256), dim=-1)
            out = br(x)
            loss = (1.0 - (out * tgt).sum(dim=-1)).mean()
            loss.backward()
            if step == 0:
                g = br.up.weight.grad
                if g is None or float(g.norm()) <= 0:
                    raise RuntimeError("第一步上投影无梯度")
            if step >= 1:
                gd = br.down.weight.grad
                if gd is None or float(gd.norm()) <= 0:
                    raise RuntimeError(f"第 {step + 1} 步低秩下投影仍无梯度")
            opt.step()
            _, delta = br.residual(x)
            max_delta_norm = max(max_delta_norm, float(delta.norm(dim=-1).max()))
            if float(delta.norm(dim=-1).max()) > br.residual_limit + 1e-6:
                raise RuntimeError("训练后残差超出 residual_limit")
            if float((out.norm(dim=-1) - 1.0).abs().max()) > 1e-4:
                raise RuntimeError("训练后输出未 L2 归一化")
        if torch.allclose(br.up.weight, w_up0):
            raise RuntimeError("up 投影未更新")
        if torch.allclose(br.down.weight, w_down0):
            raise RuntimeError("down 投影未更新")
        return {"up_changed": True, "down_changed": True,
                "max_delta_norm": round(max_delta_norm, 6), "limit": br.residual_limit}

    def chk_domain_adapter():
        torch.manual_seed(3)
        ad = SingingDomainAdapter(192, 64, max_delta_norm=0.20, zero_init_output=True)
        nparam = int(sum(x.numel() for x in ad.parameters()))
        if nparam != 25216:
            raise RuntimeError(f"SingingDomainAdapter 参数量 {nparam} != 25216")
        x = torch.randn(4, 192)
        out = ad(x)
        base = F.normalize(x, dim=-1)
        if float((out - base).abs().max()) > 1e-6:
            raise RuntimeError("零初始化时输出不等于恒等归一化")
        if float(ad.delta(x).abs().max()) > 1e-6:
            raise RuntimeError("零初始化 delta 非零")
        y = F.normalize(torch.randn(4, 192), dim=-1)
        loss = (1.0 - (ad(x) * y).sum(dim=-1)).mean()
        loss.backward()
        if ad.fc2.weight.grad is None or float(ad.fc2.weight.grad.norm()) <= 0:
            raise RuntimeError("adapter 输出层无梯度")
        return {"params": nparam, "zero_init_identity": True, "max_delta_norm": ad.max_delta_norm}

    # ---------- 执行 ----------
    run("A1_lock_file", chk_lock_file)
    run("A2_weight_hash", chk_weight_hash)
    run("A3_strict_load", chk_strict_load)
    run("A4_output_and_freeze", chk_frozen)
    run("A5_param_count_recorded", lambda: chk_frozen())
    run("C1_eval_under_train", chk_eval_under_train)
    run("C2_bn_buffers_frozen", chk_bn_frozen)
    run("C3_deterministic_repeat", chk_deterministic)
    run("B1_fbank_contract", chk_fbank)
    run("B2_resample_24_48_96k", chk_resample)
    run("B3_rejects_invalid_inputs", chk_rejects_invalid)
    run("B4_encode_16k_shape_norm", chk_encode_16k)
    run("D1_identity_bridge_contract", chk_bridge_contract)
    run("D2_identity_bridge_train_steps", chk_bridge_training)
    run("D3_domain_adapter_contract", chk_domain_adapter)

    failed = [k for k, v in checks.items() if not v["ok"]]
    passed = not failed
    report = {
        "backend": backend,
        "config_backend": str(spk.backend),
        "device": args.device,
        "strict": bool(args.strict),
        "passed": passed,
        "failed": failed,
        "checks": checks,
        "config_contract": {
            "route": str(spk.route),
            "model_id": str(spk.model.id),
            "revision": str(spk.model.revision),
            "architecture": str(spk.model.architecture),
            "embedding_size": int(spk.model.embedding_size),
            "frontend_version": FRONTEND_VERSION,
            "dither": float(spk.frontend.dither),
            "mean_normalization": bool(spk.frontend.mean_normalization),
            "reuse_svs_mel": bool(spk.frontend.reuse_svs_mel),
        },
    }
    if args.output:
        out_path = os.path.abspath(args.output)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print(f"[22] 已写入 {out_path}")
    print(f"[22] 结果: {len(checks) - len(failed)}/{len(checks)} 通过"
          + (f"；失败={failed}" if failed else ""))
    if args.strict and failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
