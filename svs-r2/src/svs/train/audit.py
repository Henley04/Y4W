"""实验 0 审计工具（专家 2026-12-19 评审问题 3/4/ref-fallback）：

1. 参数审计 `audit_parameters`：列出 trainable / frozen / LoRA / reinitialized
   参数名称与数量，核对 vocoder.frozen / use_lora / first_layer_reinit 的真实行为
   （VAE-SiFiGAN wrapper 不消费 use_lora、reinit_first_layer 为空操作）。
2. 参考音色回退审计 `audit_ref_fallback`：统计 train/val/overall 以及 per singer /
   per source 的 ref_mel 回退目标自身比例，支持 `data.forbid_ref_fallback=true`
   严格禁止回退（build/04 调用时抛错）。
"""
from __future__ import annotations

import json
import math
import os
import re

import numpy as np
import torch

from ..data.reference import build_reference_selection


# ---------------------------------------------------------------------------
# 元数据推断（source / singer）
# ---------------------------------------------------------------------------
_SOURCE_TOKENS = (
    ("gtsinger", "gtsinger_ja"),
    ("namine", "namine"),
    ("jacappella", "jacappella"),
    ("pjs_corpus", "pjs_corpus"),
    ("pjs", "pjs_corpus"),
    ("oniku", "oniku"),
    ("kiritan", "kiritan"),
    ("jsut", "jsut_song"),
    ("jvs_music", "jvs_music"),
    ("jvnv", "jvnv"),
    ("soulx", "soulx_singer_jp"),
)


def infer_source(item):
    """从 manifest item 推断数据源名（per source 统计/分组用）。

    优先显式字段 source/corpus/dataset/dataset_name；否则从 audio_path/track_id/
    feature_path/id 的关键词识别已知语料；再退回 audio_path 的语料父目录名；
    全部缺失返回 "unknown"（绝不静默伪造具体来源）。
    """
    if not isinstance(item, dict):
        return "unknown"
    for key in ("source", "corpus", "dataset", "dataset_name"):
        val = item.get(key)
        if val not in (None, ""):
            return str(val)
    text = " ".join(str(item.get(k, "") or "") for k in
                    ("audio_path", "track_id", "feature_path", "id")).lower()
    for token, name in _SOURCE_TOKENS:
        if token in text:
            return name
    ap = str(item.get("audio_path") or "").replace("\\", "/")
    parts = [p for p in ap.split("/") if p]
    # 取 .../GTSinger/Japanese/xxx 这类语料目录：audio_path 上一级目录名通常太细，
    # 从根往下找已知目录 token；找不到就用首个非盘符目录名或 unknown。
    for p in parts:
        low = p.lower()
        for token, name in _SOURCE_TOKENS:
            if token in low:
                return name
    if item.get("bucket") and not ap and not item.get("track_id"):
        return "synthetic"
    return "unknown"


def infer_singer(item):
    """从 manifest/npz item 推断歌手标签（字符串）。"""
    if not isinstance(item, dict):
        return "unknown"
    for key in ("singer_name", "singer", "artist", "singer_id"):
        val = item.get(key)
        if val not in (None, ""):
            return str(val)
    spk = item.get("spk_id")
    if spk is not None:
        try:
            return str(int(np.asarray(spk).reshape(-1)[0]))
        except (TypeError, ValueError):
            pass
    tid = str(item.get("track_id") or "")
    if "|" in tid:
        return tid.split("|", 1)[0]
    return "unknown"


def _safe_json_label(label):
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", str(label)) or "unknown"


def _read_number(item, keys, frame_rate=200.0):
    """从 item 读首个标量数值；valid_len 缺失时返回 None。"""
    if not isinstance(item, dict):
        return None
    for k in keys:
        if k not in item:
            continue
        try:
            v = float(np.asarray(item[k]).reshape(-1)[0])
            if math.isfinite(v):
                return v
        except (TypeError, ValueError, IndexError):
            continue
    return None


# ---------------------------------------------------------------------------
# 参数审计
# ---------------------------------------------------------------------------
def _tensor_names(entries):
    return [{"name": n, "numel": int(p.numel()),
             "shape": list(p.shape), "dtype": str(p.dtype),
             "requires_grad": bool(p.requires_grad),
             "module": n.rsplit(".", 1)[0] if "." in n else ""}
            for n, p in entries]


def audit_parameters(model, cfg=None, optimizer=None, context="",
                     reinitialized_names=None):
    """生成参数/冻结/LoRA/reinit 审计字典（可直接 json.dump）。

    参数:
      model: SVSSystem（含 named_parameters）
      cfg:   配置对象（读 vocoder.frozen/use_lora/first_layer_reinit）
      optimizer: 可选；传入时核对 trainable 参数与 optimizer 参数集合一致性
      reinitialized_names: 可选；调用方实际执行重初始化后的参数名列表
    """
    named = list(model.named_parameters())
    trainable = [(n, p) for n, p in named if p.requires_grad]
    frozen = [(n, p) for n, p in named if not p.requires_grad]
    lora = [(n, p) for n, p in named
            if ".lora_" in n or n.startswith("lora_") or ".lora_a" in n or ".lora_b" in n]
    lora_trainable = [(n, p) for n, p in lora if p.requires_grad]
    voc = getattr(model, "vocoder", None)
    loaded_names = set(getattr(voc, "_loaded_params", None) or set()) if voc is not None else set()
    # 已加载官方权重的 LoRA base 必须冻结；部分加载时未加载的 base 按设计保持可训
    # （否则随机初始化的 base 被永久冻结）。只有「已加载却仍可训」才算泄漏。
    # 二次评审 P0：上一版 `not loaded_names or n in loaded_names` 在无预训练权重
    # （loaded_names 为空）时把所有可训 base 误报为泄漏，与设计目标正好相反。
    # 只有"确实加载过官方权重、且仍可训"的 base 才算泄漏。
    lora_base_leaked = [
        (n, p) for n, p in named
        if ".base." in n and p.requires_grad and n in loaded_names
    ]
    vcfg = getattr(cfg, "vocoder", None) if cfg is not None else None
    voc_type = type(voc).__name__ if voc is not None else None
    is_vae_wrapper = bool(voc is not None and (
        voc_type == "VAESiFiGANWrapper"
        or (hasattr(voc, "core") and not hasattr(voc, "lora_injected"))))
    voc_cfg_frozen = bool(getattr(vcfg, "frozen", False)) if vcfg is not None else None
    voc_cfg_use_lora = bool(getattr(vcfg, "use_lora", False)) if vcfg is not None else None
    voc_cfg_reinit = bool(getattr(vcfg, "first_layer_reinit", False)) if vcfg is not None else None
    voc_named = [(f"vocoder.{n}", p) for n, p in voc.named_parameters()] if voc is not None else []
    voc_trainable = [(n, p) for n, p in voc_named if p.requires_grad]
    voc_frozen = [(n, p) for n, p in voc_named if not p.requires_grad]
    lora_injected = int(getattr(voc, "lora_injected", 0) or 0) if voc is not None else 0
    voc_lora_effective = bool(
        voc is not None and not is_vae_wrapper
        and bool(getattr(voc, "use_lora", False)) and lora_injected > 0)
    voc_trainable_lora = [(n, p) for n, p in lora_trainable if n.startswith("vocoder.")]

    # 重初始化：默认 04 只是冻结预训练声码器，不调用 reinit_first_layer。
    if reinitialized_names is None:
        reinitialized_names = []
    # 二次评审 P0-4：上一版 "reinitialized_params": 0 是硬编码，审计不完整。
    # 按参数名映射真实 numel（找不到名字时记 0，不静默造数）。
    name_to_param = dict(named)
    reinitialized_params = sum(
        int(name_to_param[n].numel()) for n in reinitialized_names
        if n in name_to_param)
    reinit_effective = bool(reinitialized_names)
    if is_vae_wrapper and voc_cfg_reinit:
        reinit_note = ("VAESiFiGANWrapper.reinit_first_layer 为空操作（VAD 输入域与预训练"
                       "一致，跳过）；未重初始化任何参数")
    elif voc_cfg_reinit and not reinit_effective:
        reinit_note = ("first_layer_reinit=true 仅 07 微调路径在加载外部预训练后生效；"
                       "当前上下文未调用 reinit_first_layer（实际重初始化 0 参数），"
                       "不会在冻结前随机重置已训练层")
    elif reinit_effective:
        reinit_note = f"实际重初始化 {len(reinitialized_names)} 个参数"
    else:
        reinit_note = "first_layer_reinit=false，未重初始化"

    warnings = []
    if is_vae_wrapper and voc_cfg_use_lora:
        warnings.append(
            "vocoder.use_lora=true 但当前是 VAESiFiGANWrapper：wrapper 不消费 LoRA"
            "（未注入任何 LoRA 参数，lora_injected=0）；use_lora 仅对旧 sifigan 后端生效")
    if voc_cfg_use_lora and voc_cfg_frozen and voc is not None:
        if voc_lora_effective and len(voc_trainable_lora) == 0:
            warnings.append(
                f"vocoder.use_lora=true 且冻结 cfg.frozen=true：已注入 {lora_injected} 层 LoRA，"
                "但 LoRA 参数也被冻结（可训 LoRA=0）")
    # 二次评审：frozen=true 语义是"冻结 base，LoRA 可按 train_lora 训练"。
    # 只有 base（非 LoRA）可训才是真违规；LoRA 可训单独审计不误报。
    voc_base_trainable = [(n, p) for n, p in voc_trainable
                          if not (".lora_" in n or ".lora_a" in n or ".lora_b" in n)]
    if voc_cfg_frozen and len(voc_base_trainable) > 0:
        warnings.append(
            f"vocoder.frozen=true 但 vocoder base 仍有 {len(voc_base_trainable)} 个可训参数张量"
            f"（{sum(int(p.numel()) for _, p in voc_base_trainable)} 元素）；"
            "若本意是'冻结 base + LoRA 可训'，请确认这些参数是否为 LoRA A/B")
    if lora_base_leaked:
        warnings.append(f"LoRA 包装的 base 参数仍有 {len(lora_base_leaked)} 个 requires_grad=True")
    if lora and not voc_lora_effective and not is_vae_wrapper:
        # 非 vocoder 的 LoRA 也算合法（未来扩展），此处仅作提示不视为错误
        pass

    opt_info = None
    if optimizer is not None:
        trainable_ids = {id(p) for _, p in trainable}
        opt_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
        leaked = [(n, p) for n, p in trainable if id(p) not in opt_ids]
        dead = [(n, p) for n, p in named if id(p) in opt_ids and not p.requires_grad]
        opt_info = {
            "optimizer_param_tensors": len(opt_ids),
            "trainable_param_tensors": len(trainable),
            "leaked_trainable_not_in_optimizer": _tensor_names(leaked)[:50],
            "leaked_count": len(leaked),
            "dead_in_optimizer_not_trainable": _tensor_names(dead)[:50],
            "dead_count": len(dead),
        }
        if leaked or dead:
            warnings.append(
                f"可训参数与 optimizer 不一致：leaked={len(leaked)} dead={len(dead)}")

    summary = {
        "total_param_tensors": len(named),
        "total_params": int(sum(int(p.numel()) for _, p in named)),
        "trainable_param_tensors": len(trainable),
        "trainable_params": int(sum(int(p.numel()) for _, p in trainable)),
        "frozen_param_tensors": len(frozen),
        "frozen_params": int(sum(int(p.numel()) for _, p in frozen)),
        "lora_param_tensors": len(lora),
        "lora_params": int(sum(int(p.numel()) for _, p in lora)),
        "lora_trainable_tensors": len(lora_trainable),
        "lora_trainable_params": int(sum(int(p.numel()) for _, p in lora_trainable)),
        "reinitialized_param_tensors": len(reinitialized_names),
        "reinitialized_params": int(reinitialized_params),
        "vocoder_type": voc_type,
        "vocoder_frozen_cfg": voc_cfg_frozen,
        "strict_vocoder_frozen": bool(voc_cfg_frozen and len(voc_trainable) == 0),
        "vocoder_base_trainable_params": int(sum(int(p.numel()) for _, p in voc_base_trainable)),
        "vocoder_lora_trainable_params": int(sum(int(p.numel()) for _, p in voc_trainable_lora)),
        "vocoder_use_lora_cfg": voc_cfg_use_lora,
        "vocoder_first_layer_reinit_cfg": voc_cfg_reinit,
        "vocoder_is_vae_wrapper": is_vae_wrapper,
        "vocoder_lora_injected": lora_injected,
        "vocoder_lora_effective": voc_lora_effective,
        "vocoder_trainable_tensors": len(voc_trainable),
        "vocoder_trainable_params": int(sum(int(p.numel()) for _, p in voc_trainable)),
        "vocoder_trainable_lora_tensors": len(voc_trainable_lora),
        "reinit_effective": reinit_effective,
        "reinit_note": reinit_note,
        "warnings": warnings,
    }
    if optimizer is not None:
        summary["optimizer_consistency_ok"] = bool(
            opt_info and opt_info["leaked_count"] == 0 and opt_info["dead_count"] == 0)
    return {
        "context": str(context),
        "summary": summary,
        "trainable": _tensor_names(trainable),
        "frozen": _tensor_names(frozen),
        "lora": _tensor_names(lora),
        "reinitialized": list(reinitialized_names),
        "vocoder_trainable": _tensor_names(voc_trainable),
        "vocoder_frozen": _tensor_names(voc_frozen),
        "optimizer": opt_info,
        "notes": [reinit_note] + warnings,
    }


def print_param_audit(audit):
    s = audit["summary"]
    print(f"[audit:params{':' + audit['context'] if audit.get('context') else ''}] "
          f"total={s['total_param_tensors']} tensors/{s['total_params']:,} params | "
          f"trainable={s['trainable_param_tensors']}/{s['trainable_params']:,} | "
          f"frozen={s['frozen_param_tensors']}/{s['frozen_params']:,} | "
          f"lora={s['lora_param_tensors']}/{s['lora_params']:,} "
          f"(trainable {s['lora_trainable_tensors']}/{s['lora_trainable_params']:,}) | "
          f"reinit={s['reinitialized_param_tensors']} effective={s['reinit_effective']}")
    print(f"[audit:vocoder] type={s['vocoder_type']} frozen_cfg={s['vocoder_frozen_cfg']} "
          f"use_lora_cfg={s['vocoder_use_lora_cfg']} lora_injected={s['vocoder_lora_injected']} "
          f"lora_effective={s['vocoder_lora_effective']} "
          f"voc_trainable={s['vocoder_trainable_tensors']}/{s['vocoder_trainable_params']:,} "
          f"reinit_cfg={s['vocoder_first_layer_reinit_cfg']}")
    print(f"[audit:reinit] {s['reinit_note']}")
    for w in s.get("warnings", []):
        print(f"[audit:params][WARN] {w}")


def save_param_audit(path, audit):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, ensure_ascii=False, indent=2)
    return path


# ---------------------------------------------------------------------------
# ref_mel 回退审计
# ---------------------------------------------------------------------------
def _read_reference_flag(item, synthetic=False):
    """返回 (is_fallback|None, method)。None 表示未知。"""
    if not isinstance(item, dict):
        return None, "missing"
    if "reference_is_target" in item:
        try:
            val = int(np.asarray(item["reference_is_target"]).reshape(-1)[0])
            return bool(val), "manifest_field"
        except (TypeError, ValueError, IndexError):
            pass
    if synthetic:
        return None, "synthetic_unknown"
    fp = item.get("feature_path")
    if fp and os.path.isfile(fp):
        try:
            with np.load(fp, allow_pickle=False) as z:
                if "reference_is_target" in getattr(z, "files", []):
                    val = int(np.asarray(z["reference_is_target"]).reshape(-1)[0])
                    return bool(val), "npz_field"
        except Exception:
            pass
    return None, "missing"


def _split_bucket(records):
    n = len(records)
    fb = sum(1 for r in records if r["fallback"])
    missing = sum(1 for r in records if r["method"] == "missing")
    unknown = sum(1 for r in records if r["method"] in ("synthetic_unknown", "missing"))
    inferred = sum(1 for r in records if r["method"] == "inferred_pool")
    sel_fn = sum(1 for r in records if r["method"].startswith("selection_function"))
    mismatch = sum(1 for r in records if "metadata_mismatch" in r["method"])
    methods = {}
    for r in records:
        methods[r["method"]] = methods.get(r["method"], 0) + 1
    secs = [r["seg_sec"] for r in records if r["seg_sec"] is not None]
    vlens = [r["valid_len"] for r in records if r["valid_len"] is not None]
    return {
        "total": n,
        "fallback": fb,
        "fallback_ratio": (fb / n) if n else 0.0,
        "missing_flag": missing,
        "unknown": unknown,
        "inferred": inferred,
        "selection_function": sel_fn,
        "metadata_mismatch": mismatch,
        "cross_split_reference": sum(1 for r in records if r.get("cross_split_reference", 0.0) > 0),
        "methods": methods,
        # 分 source/singer 分段长度（需求：fallback ratio + segment length）。
        "segment_length_sec_mean": float(np.mean(secs)) if secs else 0.0,
        "segment_length_sec_median": float(np.median(secs)) if secs else 0.0,
        "valid_len_mean": float(np.mean(vlens)) if vlens else 0.0,
    }


def audit_ref_fallback(dataset, train_ids=None, val_ids=None, forbid=False):
    """统计 ref_mel 回退目标自身的比例（overall/train/val × per singer/source）。

    - 真实数据：**直接使用 build_reference_selection(items)**（01/dataset/审计单一真源），
      逐条输出 target_id/reference_id/selection_method，与 dataloader 逐位同源；
      manifest/npz 字段若与真值冲突只计数（metadata_mismatch），不覆盖真值。
    - 合成数据无 manifest：按非回退处理（method="synthetic_unknown"）。
    - 全量落盘 selection_trace / fallback_ids / metadata_mismatch_ids /
      cross_split_reference_ids，reference_pool_scope 明确为 full_dataset。
    - forbid=True 且 train/val 任何回退 > 0 时抛 RuntimeError。
    """
    items = list(getattr(dataset, "items", []) or [])
    n = len(items)
    if train_ids is None and val_ids is None:
        train_ids, val_ids = list(range(n)), []
    train_ids = list(train_ids or [])
    val_ids = list(val_ids or [])
    is_synth = bool(getattr(dataset, "synthetic", False))

    # 同歌手池（推断缺失标记用）：singer_label -> set(曲目/音频 key)
    singer_pool = {}
    for idx, it in enumerate(items):
        if not isinstance(it, dict):
            continue
        sl = infer_singer(it)
        key = str(it.get("audio_path") or it.get("track_id") or it.get("id") or idx)
        singer_pool.setdefault(sl, set()).add(key)

    # 二次评审 P0-3：**真值审计必须复用真实选择函数**。此前用 manifest/npz 字段 +
    # `len(singer_pool)<=1` 启发式，可能与 SVSDataset.__getitem__ 实际选到的 ref_mel 漂移；
    # build_reference_selection 是 01 提取 / dataset.__getitem__ / 本审计的单一真源。
    # 函数内导入：避免 svs.train.audit <-> svs.data.reference 潜在循环依赖；
    # 与 dataset.py 的 `from .reference import build_reference_selection` 是同一函数对象。
    selections = None
    if not is_synth:
        from svs.data.reference import build_reference_selection as _brs
        selections = _brs(items)
    recs = []
    for idx, it in enumerate(items):
        # 真实数据可能是特征 dict（含 feature_path? 合成 items 是特征数组 dict）
        manifest_like = it if isinstance(it, dict) else {}
        if is_synth and "feature_path" not in manifest_like and "singer_id" not in manifest_like:
            # 合成特征 dict 没有 manifest 元数据：按 synthetic 处理
            singer_label = infer_singer({**manifest_like, **({"spk_id": manifest_like.get("spk_id")}
                                                             if "spk_id" in manifest_like else {})})
            source_label = "synthetic"
        else:
            singer_label = infer_singer(manifest_like)
            source_label = infer_source(manifest_like)
        stored_flag, stored_method = _read_reference_flag(manifest_like, synthetic=is_synth)
        if selections is not None and idx < len(selections):
            # 真值：与 dataloader 逐条相同的选择结果（含 reference_id / selection_method）。
            sel = selections[idx]
            flag = bool(sel["reference_is_target"])
            method = "selection_function"
            reference_id = sel["reference_id"]
            selection_method = sel["selection_method"]
            # 元数据字段与真实选择不一致 → 单独计数告警（不得静默覆盖真值）。
            if stored_flag is not None and bool(stored_flag) != flag:
                method = "selection_function+metadata_mismatch"
        else:
            # 合成数据无 manifest：沿用旧行为（非回退），并按 pool 启发式兜底。
            flag, method = stored_flag, stored_method
            if flag is None and not is_synth:
                pool = singer_pool.get(singer_label, set())
                flag = len(pool) <= 1
                method = "inferred_pool"
            if flag is None:
                flag = False
            reference_id = None
            selection_method = None
        vlen = _read_number(manifest_like, ("valid_len",))
        hours = _read_number(manifest_like, ("seg_duration_hours", "duration_hours"))
        seg_sec = (hours * 3600.0 if hours is not None else
                   (vlen / 200.0 if vlen is not None else None))
        recs.append({"idx": idx, "fallback": bool(flag), "method": method,
                     "singer": singer_label, "source": source_label,
                     "valid_len": vlen, "seg_sec": seg_sec,
                     "target_id": str(it.get("audio_path") or it.get("id") or idx)
                     if isinstance(it, dict) else str(idx),
                     "reference_id": reference_id,
                     "selection_method": selection_method})

    # 二次评审 P1-5.2：reference pool 在全量 items 上构建（与 01/dataloader 一致），
    # 因此 train 样本可能引用 val 曲目、val 样本可能引用 train 曲目。这里显式统计
    # 跨 split 引用数量，让"是否允许跨 split 参考"成为可见实验定义而非隐含行为。
    split_of_path = {}
    for rid_, grp in (("train", train_ids), ("val", val_ids)):
        for i in grp:
            if i < len(recs):
                split_of_path[recs[i]["target_id"]] = rid_
    for r in recs:
        r["reference_split"] = split_of_path.get(r["reference_id"], "outside_split")
        r["cross_split_reference"] = float(
            r["reference_split"] not in ("outside_split", "")
            and r["reference_split"] != split_of_path.get(r["target_id"], "outside_split")
        )

    rec_by_idx = {r["idx"]: r for r in recs}
    train_recs = [rec_by_idx[i] for i in train_ids if i in rec_by_idx]
    val_recs = [rec_by_idx[i] for i in val_ids if i in rec_by_idx]
    all_sel = train_recs + val_recs

    def _per(key_name):
        out = {}
        labels = sorted({r[key_name] for r in all_sel})
        for lab in labels:
            tr = [r for r in train_recs if r[key_name] == lab]
            va = [r for r in val_recs if r[key_name] == lab]
            both = tr + va
            out[lab] = {
                "train": _split_bucket(tr),
                "val": _split_bucket(va),
                "overall": _split_bucket(both),
            }
        return out

    audit = {
        "synthetic": is_synth,
        "forbid_ref_fallback": bool(forbid),
        "overall": _split_bucket(all_sel),
        "train": _split_bucket(train_recs),
        "val": _split_bucket(val_recs),
        "per_singer": _per("singer"),
        "per_source": _per("source"),
        "selected_index_coverage": {
            "dataset_items": n,
            "train_selected": len(train_recs),
            "val_selected": len(val_recs),
            "unselected": max(0, n - len(all_sel)),
        },
    }
    violations = []
    for split in ("train", "val"):
        for r in ([rec_by_idx[i] for i in (train_ids if split == "train" else val_ids)
                   if i in rec_by_idx]):
            if r["fallback"]:
                violations.append({"split": split, "idx": r["idx"],
                                   "singer": r["singer"], "source": r["source"],
                                   "method": r["method"]})
    audit["violations_preview"] = violations[:20]
    audit["violation_count"] = len(violations)
    # 二次评审 P1-5.3：全量逐样本真实选择轨迹（target_id/reference_id/fallback/
    # selection_method/reference_split/cross_split），不再只给 preview。
    # 真实数据几千条 JSON 可承受；preview 保留兼容旧读取方。
    trace_keys = ("idx", "target_id", "reference_id", "fallback",
                  "selection_method", "method", "reference_split", "cross_split_reference")
    audit["selection_trace"] = [{k: r.get(k) for k in trace_keys} for r in all_sel]
    audit["selection_trace_preview"] = audit["selection_trace"][:20]
    audit["selection_trace_count"] = len(all_sel)
    audit["fallback_ids"] = [r["target_id"] for r in all_sel if r["fallback"]]
    audit["metadata_mismatch_ids"] = [
        r["target_id"] for r in all_sel if "metadata_mismatch" in r["method"]]
    audit["cross_split_reference_ids"] = [
        {"target_id": r["target_id"], "reference_id": r["reference_id"],
         "reference_split": r["reference_split"]}
        for r in all_sel if r.get("cross_split_reference", 0.0) > 0]
    audit["reference_pool_scope"] = (
        "full_dataset" if selections is not None else "none")
    audit["reference_pool_scope_note"] = (
        "reference pool built from all dataset items (same as 01/dataloader); "
        "train/val may reference each other's tracks — see cross_split_reference_ids")
    audit["selection_source"] = ("selection_function" if selections is not None
                                 else (("synthetic_unknown" if is_synth else "inferred_pool")))
    if forbid and violations:
        raise RuntimeError(
            "[ref_fallback][FATAL] data.forbid_ref_fallback=true 但存在 "
            f"{len(violations)} 条 ref_mel 回退目标自身（train={audit['train']['fallback']}, "
            f"val={audit['val']['fallback']}）；示例: {violations[:3]}。"
            "请为缺失歌手补充同人异句参考或过滤这些样本。")
    return audit


def print_ref_fallback_audit(audit):
    def fmt(b):
        return (f"{b['fallback']}/{b['total']} ({b['fallback_ratio'] * 100:.2f}%)"
                f"[missing={b['missing_flag']}, inferred={b['inferred']}]")
    print(f"[audit:ref_fallback] overall={fmt(audit['overall'])} | "
          f"train={fmt(audit['train'])} | val={fmt(audit['val'])}")
    for split in ("train", "val"):
        bad = {k: v[split]["fallback_ratio"] for k, v in audit["per_source"].items()
               if v[split]["total"] > 0}
        if bad:
            print("[audit:ref_fallback] per_source "
                  f"{split}: " + ", ".join(f"{k}={r * 100:.1f}%" for k, r in sorted(bad.items())))
    bad_s = {k: v["overall"]["fallback_ratio"] for k, v in audit["per_singer"].items()
             if v["overall"]["total"] > 0}
    if bad_s:
        print("[audit:ref_fallback] per_singer overall: " +
              ", ".join(f"{k}={r * 100:.1f}%" for k, r in sorted(bad_s.items())[:30]))


def save_ref_fallback_audit(path, audit):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, ensure_ascii=False, indent=2)
    return path
