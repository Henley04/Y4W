#!/usr/bin/env python3
"""v1.1 无源高频生成器训练：LightHighFreqGenerator（24 kHz 主干完全不动）。

监督口径：
- x_24k  : dataset 的 wav（目标域 24 kHz 波形）；
- x_up48 : sinc 上采样到 48 kHz，作为生成器输入；
- x_src48: 48 kHz 源高频监督。真实场景应来自 800h 分离的 44.1k→48k 缓存，
           数据集 npz 中提供 `wav_48k` 字段（[T] 24→48k 对齐波形）即可自动使用；
           若字段缺失则用 wav 上采样作为 **smoke 占位伪源** —— 它没有真实高频，
           仅用于验证训练通路，真实训练必须替换成 48k 分离缓存。

损失调用当前实际签名 highfreq_generator_loss(h_pred, x_src48, cfg)：x_up48 是
生成器输入，不进损失；函数内部对 h_pred 与 x_src48 的高通带做 STFT 幅度 L1、
时域对齐 L1 和低频带能量惩罚。
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time

import torch
from torch.optim import Adam

from scripts_common import add_common_args, build, default_out
from svs.config import load_config, resolve_config_path
from svs.models.highfreq import LightHighFreqGenerator, highfreq_generator_loss, sinc_upsample

# highfreq.enabled 门（TRAINING_PRE_TODO §3.2：第一版 48k 旁路默认关闭，不运行）。
_GATE_MSG = (
    "[highfreq][FATAL] cfg.highfreq.enabled=false：第一版 48k 高频旁路按方案关闭"
    "（base/15h 均 enabled:false，TRAINING_PRE_TODO §3.2 要求第一版不运行）。"
    "恢复训练需同时满足：\n"
    "  1) 配置显式 highfreq.enabled=true；\n"
    "  2) history 有界（HISTORY_MAXLEN 类守护，长跑内存不线性增长）；\n"
    "  3) 真实 48k 监督源（数据集 npz 提供 wav_48k 字段；上采样伪源仅限 smoke 占位）；\n"
    "  4) 对齐损失（时域对齐 L1）在损失函数中实际生效；\n"
    "  5) 产出的 generator ckpt 有明确标记（payload 含可识别字段），供部署侧校验。\n"
    "确认以上各项后重跑；确需无视本门（不推荐）显式加 --force。"
)


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__), __doc__)
    p.add_argument("--force", action="store_true",
                   help="显式绕过 highfreq.enabled 门强制运行（第一版 48k 默认关闭；"
                        "仅用于通路验证，产出不可交付）")
    args = p.parse_args()
    # 门检查放在最前（build 之前）：enabled=false 时拒绝运行，不构建数据集、不落盘。
    # 只读 yaml（不加载 80MB 权重、不建模型），--help 仍由 argparse 在此之前正常处理。
    cfg_pre = load_config(resolve_config_path(args.config), args.overrides)
    hf_cfg = getattr(cfg_pre, "highfreq", None)
    hf_enabled = bool(getattr(hf_cfg, "enabled", False)) if hf_cfg is not None else False
    if not hf_enabled:
        if not args.force:
            print(_GATE_MSG, file=sys.stderr)
            sys.exit(2)
        print("[highfreq][WARN] --force 已指定：highfreq.enabled=false 仍继续运行。"
              "产出仅用于通路验证，不可交付（第一版 48k 旁路默认关闭）。", file=sys.stderr)
    # 只需要 cfg/dataset/loader，不构建 SVSSystem（避免与主声码器训练耦合）
    cfg, dataset, loader, _ = build(args, need_model=False)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print(f"[highfreq][warn] 请求 {args.device} 但 CUDA 不可用，退回 CPU")
        args.device = "cpu"
    device = torch.device(args.device)

    gen = LightHighFreqGenerator().to(device)
    start_step = 0
    opt_state = None
    if args.ckpt:
        payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        sd = payload.get("generator", payload.get("model", payload))
        try:
            gen.load_state_dict(sd, strict=True)
        except (RuntimeError, TypeError, KeyError, ValueError) as exc:
            raise RuntimeError(f"[highfreq] 续训权重加载失败（strict=True）: {args.ckpt}: {exc}") from exc
        start_step = int(payload.get("step", 0))
        opt_state = payload.get("optimizer")
        print(f"[highfreq] 续训：已加载 {args.ckpt} (step={start_step})")

    lr = float(getattr(cfg.train, "hf_lr", cfg.train.lr))
    grad_norm = float(getattr(cfg.train, "hf_grad_norm",
                              getattr(cfg.train, "voc_grad_norm", 10.0)))
    opt = Adam(gen.parameters(), lr=lr)
    if opt_state is not None:
        try:
            opt.load_state_dict(opt_state)
            print("[highfreq] 续训：optimizer 状态已恢复")
        except (RuntimeError, TypeError, KeyError, ValueError) as exc:
            print(f"[highfreq][warn] optimizer 状态恢复失败，从初始状态继续: {exc}")
    elif args.ckpt:
        print("[highfreq][warn] checkpoint 未保存 optimizer 状态，从初始状态继续")
    amp = bool(getattr(cfg.train, "amp", False)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if str(getattr(cfg.train, "amp_dtype", "bf16")).lower() == "bf16" \
        else torch.float16
    use_scaler = amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    def autocast():
        return torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp) \
            if amp else contextlib.nullcontext()

    out = default_out(args, "highfreq_gen")
    os.makedirs(out, exist_ok=True)
    gen.train()
    step, warned_pseudo, t0, history = start_step, False, time.perf_counter(), []
    while step < cfg.train.max_steps:
        for raw in loader:
            if step >= cfg.train.max_steps:
                break
            batch = {k: v.to(device) for k, v in raw.items() if torch.is_tensor(v)}
            x_24k = batch["wav"].unsqueeze(1)                      # [B,1,T24]
            x_up48 = sinc_upsample(x_24k, factor=2,
                                   orig_freq=int(cfg.audio.sample_rate))
            if "wav_48k" in batch:
                # 第七轮 Q8：校验 48k 监督与 24k 主干起点/时长一致（00b 已按同源截取）。
                # 正常 wav_48k 长度应≈wav 的 2 倍；若明显短于 24k wav，说明错位/段错配。
                n24 = int(batch["wav"].shape[-1]); n48 = int(batch["wav_48k"].shape[-1])
                if n48 < n24:
                    raise ValueError(
                        f"[highfreq] wav_48k({n48}) 短于 wav_24k({n24})：48k 监督与 24k 主干"
                        "起点/分段不一致，请用带 start_sample 的新版 00b 重生成缓存")
                x_src48 = batch["wav_48k"].unsqueeze(1)            # 真实 48k 分离缓存
            else:
                # smoke 占位伪源：仅验证训练通路，绝不可当作真实高频监督使用
                if not warned_pseudo:
                    print("[highfreq][warn] 数据集无 wav_48k，使用 wav 上采样作为伪源"
                          "（smoke 占位；真实训练需换成 48k 分离缓存）")
                    warned_pseudo = True
                x_src48 = x_up48.detach().clone()
            n = min(x_up48.shape[-1], x_src48.shape[-1])
            x_up48, x_src48 = x_up48[..., :n], x_src48[..., :n]

            with autocast():
                h_pred = gen(x_up48)
            # STFT/istft 在 fp16 下数值不稳（CPU MKL 甚至直接不支持），
            # 损失固定用 fp32；autocast 覆盖生成器主干，AMP 训练依然生效。
            loss, metrics = highfreq_generator_loss(h_pred.float(), x_src48, cfg)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if use_scaler:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(gen.parameters(), grad_norm)
            scaler.step(opt)
            scaler.update()

            history.append({"step": step, "loss": float(loss.detach()), **metrics})
            if step % cfg.train.log_every == 0:
                print(f"[highfreq] step={step} loss={loss.item():.6f} {metrics}")
            step += 1
            if cfg.train.save_every and step and step % cfg.train.save_every == 0:
                torch.save({"generator": gen.state_dict(), "optimizer": opt.state_dict(),
                            "step": step}, os.path.join(out, "highfreq_gen.pt"))

    ckpt_path = os.path.join(out, "highfreq_gen.pt")
    torch.save({"generator": gen.state_dict(), "optimizer": opt.state_dict(),
                "step": step}, ckpt_path)
    sec_per_step = (time.perf_counter() - t0) / max(1, step - start_step)
    # 续训起点已等于 max_steps 时循环体不执行，history 为空，不能取 history[-1]。
    last = f"末步 loss={history[-1]['loss']:.6f}" if history \
        else "本次无训练步（start_step 已达 max_steps）"
    print(f"[highfreq] 完成：steps={step}，sec/step={sec_per_step:.4f}，{last}，权重={ckpt_path}")


if __name__ == "__main__":
    main()
