#!/usr/bin/env python3
"""参数规模审计（第五轮专家建议 P0-1，事实口径对齐）。

**不要猜数**：由代码真实构建 SVSSystem 后按模块统计参数，输出意见要求的字段：

    total / trainable / frozen / vae_sifigan / speaker_encoder /
    speaker_projection / acoustic_decoder / score_encoder / auxiliary_heads / by_module

并强制校验两条恒等式：

    sum(by_module.values()) == total        （按顶层模块互斥完备划分）
    trainable + frozen == total             （requires_grad 二分）

四种口径严格分列，不混用：
    full_model          : model.named_parameters() 全量
    deploy_resident     : deploy_modules() 常驻（score/lyric/decoder/vocoder/spk[/hf]）
    trainable           : 04 声学训练下 requires_grad=True（模拟冻结后端后）
    deploy_oneoff       : 部署一次性（spk_encoder 提 embedding 后不常驻于渲染循环）

默认按 04 声学训练语义冻结 vocoder/voc_disc/highfreq/spk_encoder 后再统计 trainable，
可用 --train-mode acoustic|natural 切换（natural=构造态，不额外冻结）。

用法：
    python scripts/count_params.py --config config/15h.yaml --device cpu \
        --json outputs/param_audit_15h.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch


def _numel(module) -> int:
    if module is None:
        return 0
    return int(sum(p.numel() for p in module.parameters()))


def _named_numel(model, prefix: str) -> int:
    return int(sum(p.numel() for n, p in model.named_parameters() if n.startswith(prefix)))


def audit(model, cfg, train_mode: str = "acoustic", context: str = ""):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from scripts_common import (
        freeze_for_acoustic_training, freeze_legacy_unused, configure_spk_encoder,
    )

    # ---- 模拟冻结态（train=04 声学训练；deploy=推理导出全冻结）----
    frozen_reasons = {}
    if train_mode == "deploy":
        for p in model.parameters():
            p.requires_grad_(False)
        frozen_reasons["all"] = "deploy mode (inference only, all params frozen)"
    elif train_mode == "acoustic":
        backend = freeze_for_acoustic_training(model)
        legacy = freeze_legacy_unused(model)
        spk_mode = str(getattr(getattr(cfg, "train", None), "spk_mode", "frozen")).lower()
        configure_spk_encoder(model, cfg, spk_mode)
        for m in backend:
            frozen_reasons[type(m).__name__] = "acoustic backend (07/11 separately)"
        for m in legacy:
            frozen_reasons[type(m).__name__] = "legacy 50Hz unused in forward_200"
        if getattr(model, "spk_encoder", None) is not None:
            frozen_reasons["spk_encoder"] = f"spk_mode={spk_mode}"
        if getattr(model, "identity_bridge", None) is not None:
            frozen_reasons["identity_bridge"] = "pretrained_external(192→256) 可训性由 configure_spk_encoder 决定"
        if getattr(model, "domain_adapter", None) is not None:
            frozen_reasons["domain_adapter"] = "S1 外载适配器：声学训练期冻结"

    named = list(model.named_parameters())
    total = int(sum(p.numel() for _, p in named))
    trainable = int(sum(p.numel() for _, p in named if p.requires_grad))
    frozen = total - trainable

    # ---- 模块级互斥完备划分（sum(by_module) == total）----
    # 顶层直接子模块名作为互斥 bucket；未被列出的顶层模块归入 "other"。
    top_level = {}
    for n, p in named:
        top = n.split(".", 1)[0] if "." in n else n
        top_level[top] = top_level.get(top, 0) + int(p.numel())
    by_module = dict(sorted(top_level.items(), key=lambda kv: -kv[1]))

    # ---- 意见要求的聚合字段（口径明确，不参与 by_module 求和）----
    voc = getattr(model, "vocoder", None)
    vae_name = type(voc).__name__ if voc is not None else None
    vae_arch = str(getattr(getattr(cfg, "vocoder", None), "arch", ""))
    vae_sifigan = _numel(voc) if vae_arch == "vae_sifigan" else 0

    spk_enc = getattr(model, "spk_encoder", None)
    speaker_encoder = _numel(spk_enc)
    # speaker projection: decoder.spk_proj（有则计，无则 null 由调用方读 None）
    dec = getattr(model, "decoder", None)
    spk_proj = getattr(dec, "spk_proj", None) if dec is not None else None
    speaker_projection = _numel(spk_proj)

    score_enc = getattr(model, "score_encoder", None)
    score_encoder = _numel(score_enc)
    # acoustic_decoder = decoder 全量（含短时/边界/timbre 辅助头；另行列出 aux 子集）
    acoustic_decoder = _numel(dec)
    lyric_entry = _numel(getattr(model, "lyric_entry", None))
    audio_entry = _numel(getattr(model, "audio_entry", None))

    # auxiliary heads（decoder + score_encoder 中明确命名的辅助/预测头）
    aux_parts = {}
    for prefix in ("decoder.boundary_head", "decoder.short_head", "decoder.unc_head",
                   "decoder.timbre", "decoder.style", "decoder.mel_refiner",
                   "score_encoder.dur_head", "score_encoder.f0_head", "score_encoder.voicing_head"):
        v = _named_numel(model, prefix)
        if v:
            aux_parts[prefix] = v
    auxiliary_heads = int(sum(aux_parts.values()))

    # ---- 四种参数口径 ----
    deploy_mods = []
    if hasattr(model, "deploy_modules"):
        try:
            deploy_mods = list(model.deploy_modules())
        except Exception:
            deploy_mods = []
    deploy_resident = int(sum(_numel(m) for m in deploy_mods))
    # 部署一次性：spk_encoder 只用于提 embedding，可在渲染前丢弃。
    deploy_oneoff = speaker_encoder
    # 部署导出图：删除训练专用头/legacy 路径（不参与 forward_200 推理输出）。
    _EXPORT_DROP_IN_DEPLOY = ("decoder.boundary_head.", "decoder.short_head.",
                              "decoder.unc_head.", "decoder.upsample.",
                              "lyric_entry.boundary_head.")
    export_dropped = int(sum(p.numel() for n, p in named if n.startswith(_EXPORT_DROP_IN_DEPLOY)))
    deploy_resident_export = deploy_resident - export_dropped
    deploy_graph_runtime = deploy_resident_export - speaker_encoder  # spk 已缓存 embedding 时
    deploy_oneoff_speaker = deploy_oneoff

    report = {
        "context": str(context),
        "train_mode": train_mode,
        "audit_mode": "deploy" if train_mode == "deploy" else "train",
        "config_nominal_route": str(getattr(getattr(cfg, "dataset", None),
                                            "nominal_route_name", "") or ""),
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "vae_sifigan": vae_sifigan,
        "vae_sifigan_type": vae_name,
        "vae_sifigan_arch": vae_arch,
        "speaker_encoder": speaker_encoder,
        "identity_bridge": _numel(getattr(model, "identity_bridge", None)),
        "domain_adapter": _numel(getattr(model, "domain_adapter", None)),
        "speaker_external_encoder": ("frozen_external_not_in_svssystem"
                                     if getattr(model, "speaker_route", "legacy") == "pretrained_external"
                                     else None),
        "speaker_projection": speaker_projection,
        "acoustic_decoder": acoustic_decoder,
        "score_encoder": score_encoder,
        "auxiliary_heads": auxiliary_heads,
        "auxiliary_heads_breakdown": aux_parts,
        "lyric_entry": lyric_entry,
        "audio_entry": audio_entry,
        "voc_disc": _numel(getattr(model, "voc_disc", None)),
        "entry_disc": _numel(getattr(model, "disc", None)),
        "highfreq": _numel(getattr(model, "highfreq", None)),
        # 四种口径
        "param_concepts": {
            "full_model": total,
            "trainable": trainable,
            "frozen": frozen,
            "vae_sifigan": vae_sifigan,
            "deploy_resident": deploy_resident,
            "deploy_resident_export": deploy_resident_export,
            "deploy_graph_runtime_with_cached_speaker": deploy_graph_runtime,
            "trainable_04_acoustic": trainable,
            "deploy_oneoff_speaker": deploy_oneoff_speaker,
            "note": ("口径含义不同，不可混加：full_model=全模型 named_parameters；trainable/frozen=当前模式 "
                     "requires_grad 二分；deploy_resident=deploy_modules() 常驻（含音频/speaker/vocoder）；"
                     "deploy_resident_export=删除训练专用辅助头与 legacy upsample 后的导出图；"
                     "deploy_graph_runtime_with_cached_speaker=再扣除一次性 spk_encoder（已缓存 embedding）；"
                     "deploy_oneoff_speaker=部署期提取音色 embedding 后不再常驻。vae_sifigan 单列。"),
        },
        "deploy_export_dropped": {
            "total": export_dropped, "prefixes": list(_EXPORT_DROP_IN_DEPLOY)},
        "by_module": by_module,
        "frozen_reasons": frozen_reasons,
    }

    # ---- 强制校验 ----
    checks = {
        "sum_by_module_eq_total": int(sum(by_module.values())) == total,
        "trainable_plus_frozen_eq_total": trainable + frozen == total,
        "vae_not_trainable_in_acoustic": (
            (train_mode != "acoustic") or (voc is None) or
            all(not p.requires_grad for p in voc.parameters())),
        "deploy_resident_export_le_resident": 0 <= deploy_resident_export <= deploy_resident,
        "deploy_graph_runtime_nonnegative": deploy_graph_runtime >= 0,
        "deploy_export_subset_of_total": 0 <= export_dropped <= total,
    }
    report["checks"] = checks
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise RuntimeError(f"[count_params] 恒等式校验失败: {failed}; report={report}")
    return report


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(here))
    sys.path.insert(0, here)
    from svs.config import load_config, resolve_config_path
    from svs.models.svs_system import SVSSystem
    from svs.utils.vae_stats import inject_vae_stats

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config/15h.yaml")
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", default=None, help="输出 JSON 路径")
    p.add_argument("--mode", default="train", choices=["train", "deploy"],
                   help="train=04 声学训练冻结口径；deploy=导出图/全冻结口径")
    p.add_argument("--train-mode", default="acoustic", choices=["acoustic", "natural", "deploy"])
    p.add_argument("--overrides", nargs="*", default=[])
    args = p.parse_args()

    # 兼容两种写法：--config 15h（仓库惯例）与 --config config/15h.yaml（意见示例）。
    cfg_path = args.config
    if os.path.isfile(cfg_path):
        pass
    elif os.path.isfile(os.path.join(os.getcwd(), cfg_path)):
        cfg_path = os.path.join(os.getcwd(), cfg_path)
    else:
        cfg_path = resolve_config_path(args.config)
    cfg = load_config(cfg_path, args.overrides)
    is_vae = str(getattr(cfg.vocoder, "arch", "")) == "vae_sifigan"
    inject_vae_stats(cfg, required=False, context="count_params")
    if is_vae and bool(getattr(cfg.vocoder, "use_lora", False)):
        cfg.vocoder.use_lora = False  # 与 build() 口径一致：VAE wrapper 不消费 LoRA

    torch.manual_seed(int(getattr(cfg.train, "seed", 0)))
    model = SVSSystem(cfg).to(args.device)
    model.eval()
    train_mode = "deploy" if args.mode == "deploy" else args.train_mode
    report = audit(model, cfg, train_mode=train_mode,
                   context=f"{args.config}@{args.device}#{args.mode}")

    # 控制台摘要
    print(f"[count_params] mode={args.mode} total={report['total']:,} "
          f"trainable={report['trainable']:,} frozen={report['frozen']:,} "
          f"vae_sifigan={report['vae_sifigan']:,} refiner={report['auxiliary_heads_breakdown'].get('decoder.mel_refiner', 0):,}")
    print(f"[count_params] score_encoder={report['score_encoder']:,} "
          f"speaker_encoder={report['speaker_encoder']:,} "
          f"identity_bridge={report.get('identity_bridge', 0):,} "
          f"domain_adapter={report.get('domain_adapter', 0):,} "
          f"speaker_projection={report['speaker_projection']:,} "
          f"acoustic_decoder={report['acoustic_decoder']:,} "
          f"auxiliary_heads={report['auxiliary_heads']:,}")
    print(f"[count_params] checks={report['checks']}")
    _pc = report['param_concepts']
    print(f"[count_params] 口径 full_model={_pc['full_model']:,} "
          f"trainable={_pc['trainable']:,} frozen={_pc['frozen']:,} "
          f"deploy_resident={_pc['deploy_resident']:,} "
          f"deploy_resident_export={_pc['deploy_resident_export']:,} "
          f"deploy_graph_runtime={_pc['deploy_graph_runtime_with_cached_speaker']:,} "
          f"deploy_oneoff={_pc['deploy_oneoff_speaker']:,}")

    if args.json:
        out = os.path.abspath(args.json)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print(f"[count_params] 已写入 {out}")


if __name__ == "__main__":
    main()
