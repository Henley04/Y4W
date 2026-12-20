#!/usr/bin/env python3
"""复现契约门（第五轮专家建议：训练前事实口径统一校验，Phase 0 不训练）。

把所有"文档说法 vs 配置实际值 vs 源码接线"的一致性检查集中到一个脚本，
在启动真实训练前一次性跑过；任一 FAIL 即拒绝开训。只读 YAML/源码/JSON，
不构建模型、不跑训练、不依赖 GPU。

校验项：
  1. local_bidirectional 下 len(local_radius)==score_layers（base/15h/smoke）。
  2. 15h 主训练 data.max_valid_frames==12800（不再被命令覆盖为 25600）。
  3. active/inactive loss 表：15h 生效 loss 与休眠 loss 的源码/配置口径一致。
  4. duration 降级：lam_duration<=0.02、strict_render_uses_input_duration=true。
  5. 边界类别平衡接线 + radius=4@200Hz。
  6. Mel Refiner：15h enabled、base 默认关闭、zero_init_output=true、event_gate=true。
  7. speaker 路线声明：Route A/B/C 文档化；random spk 不得标 Zero-shot（源码/文档检查）。
  8. 参数审计文件存在且恒等式成立（若 --param-audit 指向的文件存在）。
  9. 吞吐口径文档固化三项（理论/wall-clock/预算）。

用法：
    python scripts/check_repro_contract.py --config config/15h.yaml \
        --param-audit outputs/param_audit_15h.json --json outputs/repro_contract.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from svs.config import load_config, resolve_config_path, validate_config_contract  # noqa: E402


def _read(path):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def run_checks(cfg, param_audit_path=None):
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})

    # 1. 配置断言（三个配置）
    for name, radius in (("base", [6, 8, 8, 10]), ("15h", [6, 8, 8]),
                         ("smoke", [6, 8])):
        c = load_config(resolve_config_path(name))
        problems = validate_config_contract(c, strict=False)
        add(f"config_contract:{name}",
           not problems and list(c.model.local_radius) == radius
           and len(c.model.local_radius) == int(c.model.score_layers),
           problems or f"layers={c.model.score_layers} radius={list(c.model.local_radius)}")

    # 2. 帧预算
    add("max_valid_frames:15h==12800",
        int(cfg.data.max_valid_frames) == 12800,
        f"max_valid_frames={cfg.data.max_valid_frames}")

    # 3. active/inactive loss 口径：04 源码真实接线
    src04 = _read(os.path.join(HERE, "04_joint_finetune.py"))
    active_keys = ["acoustic_reconstruction", "mel_delta_loss", "mel_delta_delta_loss",
                   "short_time_loss", "boundary_bce_loss", "auxiliary_losses"]
    add("active_losses_wired", all(k in src04 for k in active_keys),
        f"missing={[k for k in active_keys if k not in src04]}")
    src_losses = _read(os.path.join(ROOT, "svs", "train", "losses.py"))
    add("boundary_loss_helper_wired",
        "def boundary_bce_loss" in src_losses and "binary_cross_entropy_with_logits" in src_losses,
        "svs/train/losses.py 提供支持 hard/soft 标签的边界 BCE（正负分别归一化）")
    inactive_cfg = {
        "use_entry_adv": bool(getattr(cfg.train, "use_entry_adv", True)),
        "bap_dim": int(getattr(cfg.model, "bap_dim", 0)),
        "use_uncertainty": bool(getattr(cfg.model, "use_uncertainty", False)),
        "use_style_condition": bool(getattr(cfg.model, "use_style_condition", False)),
    }
    add("inactive_losses_off:15h",
        (not inactive_cfg["use_entry_adv"]) and inactive_cfg["bap_dim"] == 0
        and (not inactive_cfg["use_uncertainty"]) and (not inactive_cfg["use_style_condition"]),
        inactive_cfg)

    # 4. duration 降级
    lam_dur = float(getattr(cfg.train, "lam_duration", 0.05))
    strict_dur = bool(getattr(cfg.train, "strict_render_uses_input_duration", False))
    add("duration_aux_downgraded",
        lam_dur <= 0.02 and strict_dur,
        f"lam_duration={lam_dur} strict_render_uses_input_duration={strict_dur}")

    # 5. 边界平衡 + radius
    bal = bool(getattr(cfg.train, "boundary_class_balanced", False))
    neg_w = float(getattr(cfg.train, "boundary_neg_weight", 1.0))
    radius200 = int(cfg.model.boundary_radius) * int(cfg.model.ds_factor)
    add("boundary_balanced+radius4",
        bal and neg_w < 1.0 and radius200 == 4
        and "boundary_class_balanced" in src04,
        f"balanced={bal} neg_w={neg_w} radius@200Hz={radius200}")

    # 6. Mel Refiner
    mr = getattr(cfg.model, "mel_refiner", None)
    mr_ok = bool(mr and getattr(mr, "enabled", False)
                 and bool(getattr(mr, "zero_init_output", False))
                 and bool(getattr(mr, "event_gate", False)))
    # 审查整改：F0-free 契约——解码器必须把 high_in(h)（未注入 F0 的投影）传给 refiner
    src_dec = _read(os.path.join(ROOT, "svs", "models", "acoustic_decoder.py"))
    f0_free_wired = ("h_event = self.high_in(h, mask=m)" in src_dec
                     and "self.mel_refiner(feat_norm, h_event" in src_dec)
    cbase = load_config(resolve_config_path("base"))
    base_mr = getattr(cbase.model, "mel_refiner", None)
    base_off = not bool(base_mr and getattr(base_mr, "enabled", False))
    add("mel_refiner:15h_on_base_off_zeroinit",
        mr_ok and base_off, f"15h={mr_ok} base_off={base_off}")
    add("mel_refiner_f0_free_wired", f0_free_wired,
        "AcousticDecoder 传入 high_in(h) 的 F0-free h_event（非 F0-conditioned h2）")

    # 7. speaker 路线文档化（第五轮权威文档）
    plan = _read(os.path.join(ROOT, "EXPERT_IMPROVEMENT_PLAN.md"))
    route_ok = (all(k in plan for k in ("Route A", "Route B", "Route C"))
                and "allow-random-spk" in plan
                and "不计入 Zero-shot" in plan)
    add("speaker_routes_documented", route_ok,
        "Route A/B/C + allow-random-spk 不计入 Zero-shot in EXPERT_IMPROVEMENT_PLAN.md §9.4")

    # 8. 参数审计恒等式
    if param_audit_path and os.path.isfile(param_audit_path):
        pa = json.load(open(param_audit_path, encoding="utf-8"))
        by = pa.get("by_module", {})
        ok = (sum(by.values()) == pa.get("total")
              and pa.get("trainable", 0) + pa.get("frozen", 0) == pa.get("total")
              and all(pa.get("checks", {}).values()))
        add("param_audit_identities", ok,
            f"total={pa.get('total')} trainable={pa.get('trainable')} frozen={pa.get('frozen')}")
    else:
        add("param_audit_identities", True, "跳过（未提供 --param-audit 或文件不存在）")

    # 9. 吞吐口径文档
    details = _read(os.path.join(ROOT, "docs", "TRAINING_DETAILS_20261219.md")) \
        if os.path.isfile(os.path.join(ROOT, "docs", "TRAINING_DETAILS_20261219.md")) else ""
    plan_has = ("1.04" in plan and "1.41" in plan and "1.5" in plan)
    add("throughput_budget_documented", plan_has,
        "理论1.04h / wall-clock外推1.41h / 工程预算1.5-2.5h in EXPERT_IMPROVEMENT_PLAN.md §9.1")

    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config/15h.yaml")
    p.add_argument("--param-audit", default=None)
    p.add_argument("--json", default=None)
    args = p.parse_args()
    cfg_path = args.config
    if not os.path.isfile(cfg_path):
        cfg_path = resolve_config_path(cfg_path)
    cfg = load_config(cfg_path)
    checks = run_checks(cfg, args.param_audit)
    n_pass = sum(c["ok"] for c in checks)
    for c in checks:
        status = "PASS" if c["ok"] else "FAIL"
        print(f"[{status}] {c['name']}: {c['detail']}")
    print(f"\n[repro_contract] {n_pass}/{len(checks)} 通过")
    if args.json:
        out = os.path.abspath(args.json)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump({"checks": checks, "passed": n_pass, "total": len(checks)},
                      fh, ensure_ascii=False, indent=2)
        print(f"[repro_contract] 已写入 {out}")
    sys.exit(0 if n_pass == len(checks) else 1)


if __name__ == "__main__":
    main()
