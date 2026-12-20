"""音色身份路线配置解析、校验与权重指纹（`speaker.route` 双轨）。

* ``legacy``：旧的自监督 ``SelfSupervisedSpeakerEncoder``（24 kHz ``ref_mel`` → 256 维），
  保留给 smoke / 消融 / 历史 checkpoint 续训，行为逐位不变。
* ``pretrained_external``：冻结外部预训练身份编码器（ERes2NetV2 等，16 kHz Kaldi FBank
  → 192 维）+ ``IdentityBridge``（192→256，等距投影 + 零初始化低秩残差）。
  编码器不进入声学训练 forward，训练/推理批次直接消费预计算 ``ref_spk_raw [B,192]``。

本模块只做纯配置与文件指纹计算（不 import torch），供 SVSSystem / 数据集 /
脚本 21/22/24 共用单一真源。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os

from svs.config import AttrDict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FRONTEND_VERSION = "kaldi_fbank80_v1"
IDENTITY_BRIDGE_VERSION = "isometric_residual_v1"
DOMAIN_ADAPTER_VERSION = "residual_mlp_v1"
CACHE_SCHEMA_VERSION = 2

ROUTE_LEGACY = "legacy"
ROUTE_PRETRAINED = "pretrained_external"
ROUTES = (ROUTE_LEGACY, ROUTE_PRETRAINED)

# 文档 §28 的初始默认配置（仅在 route=pretrained_external 时填充缺省键）。
DEFAULT_PRETRAINED_SPEAKER = {
    "route": ROUTE_PRETRAINED,
    "backend": "eres2netv2",
    "enabled": True,
    "pretrained_required": True,
    "allow_random_init": False,
    "allow_partial_load": False,
    "model": {
        "id": "iic/speech_eres2netv2_sv_zh-cn_16k-common",
        "revision": "v1.0.1",
        "checkpoint": "pretrained/speaker/eres2netv2/pretrained_eres2netv2.ckpt",
        "weights_lock": "config/speaker_weights.lock.json",
        "architecture": "ERes2NetV2",
        "feat_dim": 80,
        "embedding_size": 192,
        "m_channels": 64,
        "baseWidth": 26,
        "scale": 2,
        "expansion": 2,
        "num_blocks": [3, 4, 6, 3],
        "pooling_func": "TSTP",
        "two_emb_layer": False,
        "frozen": True,
        "eval_mode": True,
        "dtype": "float32",
    },
    "frontend": {
        "input": "waveform",
        "sample_rate": 16000,
        "mono_channel": 0,
        "resampler": "scipy_resample_poly",
        "kaiser_beta": 10.0,
        "type": "kaldi_fbank",
        "num_mel_bins": 80,
        "dither": 0.0,
        "mean_normalization": True,
        "variance_normalization": False,
        "reuse_svs_mel": False,
    },
    "enrollment": {
        "min_input_sec": 1.0,
        "min_normal_sec": 3.0,
        "target_chunk_sec": 4.0,
        "minimum_chunk_sec": 2.0,
        "candidate_stride_sec": 2.0,
        "max_selected_chunks": 5,
        "preferred_total_sec": 20.0,
        "allow_overlap_selected": False,
        "l2_before_pooling": True,
        "l2_after_pooling": True,
        "pooling": "robust_quality_weighted_mean",
    },
    "cache": {
        "enabled": True,
        "raw_embedding": True,
        "dtype": "float32",
        "dim": 192,
        "cache_dir": "outputs/speaker_cache/eres2netv2",
        "verify_audio_hash": True,
        "verify_weight_hash": True,
        "verify_frontend_version": True,
    },
    "domain_adapter": {
        "enabled": False,
        "type": "residual_mlp",
        "dim": 192,
        "hidden_dim": 64,
        "max_delta_norm": 0.20,
        "zero_init_output": True,
        "freeze_during_acoustic_training": True,
        "checkpoint": None,
    },
    "identity_bridge": {
        "enabled": True,
        "input_dim": 192,
        "output_dim": 256,
        "rank": 16,
        "type": "isometric_residual",
        "max_delta_norm": 0.15,
        "zero_init_output": True,
        "trainable": True,
    },
    "reference_policy": {
        "same_singer": True,
        "different_source_track": True,
        "forbid_reference_is_target": True,
        "forbid_augmentation_sibling": True,
        "reference_count_prob": {"1": 0.40, "2": 0.30, "3": 0.20, "4": 0.05, "5": 0.05},
    },
    "injection": {
        "speaker_dim": 256,
        "low_blocks": [False, False, False, True, True, True],
        "high_timbre_adapter": True,
        "high_timbre_rank": 8,
        "high_adapter_position": "after_high_branch",
        "inject_score_encoder": False,
        "inject_timing": False,
        "inject_duration_head": False,
        "inject_physical_f0": False,
    },
    "deployment": {
        "runtime": "onnxruntime",
        "precision": "float32",
        "intra_op_threads": 2,
        "inter_op_threads": 1,
        "cache_compiled_singer": True,
        "unload_encoder_after_enrollment": True,
    },
}

# `speaker.backend` → 期望 architecture（避免配置与权重错配）
BACKEND_ARCH = {
    "eres2netv2": "ERes2NetV2",
    "campplus": "CAMPPlus",
    "ecapa_eval": "ECAPA_TDNN",
}
IDENTITY_EMBEDDING_DIM = 192


def _deep_merge(base: dict, override) -> dict:
    """把 override 递归合入 base 的深拷贝；override 非 mapping 时直接替换。"""
    out = copy.deepcopy(base)
    if override is None:
        return out
    if not isinstance(override, dict):
        return copy.deepcopy(override)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve_repo_path(path: str | None) -> str | None:
    """把仓库相对路径解析为绝对路径；已是绝对路径则原样返回。"""
    if path in (None, ""):
        return None
    p = str(path)
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(REPO_ROOT, p))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def get_speaker_cfg(cfg) -> AttrDict:
    """读取 ``cfg.speaker`` 并补齐缺省值。

    - 无 ``speaker`` 段或未写 ``route``：视为 legacy（旧配置/旧 checkpoint 零改动）。
    - ``route=legacy``：只返回 route 与显式给出的键，不注入 pretrained 默认值。
    - ``route=pretrained_external``：用文档 §28 的默认值递归补齐。
    """
    raw = getattr(cfg, "speaker", None) if cfg is not None else None
    if raw is None:
        return AttrDict.from_dict({"route": ROUTE_LEGACY})
    raw = dict(raw)
    route = str(raw.pop("route", ROUTE_LEGACY) or ROUTE_LEGACY).strip().lower()
    if route == ROUTE_LEGACY:
        out = {"route": ROUTE_LEGACY}
        out.update(raw)
        return AttrDict.from_dict(out)
    merged = _deep_merge(DEFAULT_PRETRAINED_SPEAKER, raw)
    merged["route"] = route
    return AttrDict.from_dict(merged)


def validate_speaker_config(cfg) -> AttrDict:
    """校验 speaker 配置契约；返回规范化后的 speaker 配置。非法即 ValueError。"""
    spk = get_speaker_cfg(cfg)
    route = str(spk.route)
    if route not in ROUTES:
        raise ValueError(f"[speaker.config] 未知 speaker.route={route!r}，应为 {ROUTES}")
    if route == ROUTE_LEGACY:
        return spk

    m, fe, cache = spk.model, spk.frontend, spk.cache
    bridge, adapter, inj = spk.identity_bridge, spk.domain_adapter, spk.injection
    backend = str(spk.backend).strip().lower()
    if backend not in BACKEND_ARCH:
        raise ValueError(f"[speaker.config] 未知 speaker.backend={backend!r}，支持 {sorted(BACKEND_ARCH)}")
    exp_arch = BACKEND_ARCH[backend]
    if str(m.architecture) != exp_arch:
        raise ValueError(
            f"[speaker.config] backend={backend} 要求 architecture={exp_arch}，"
            f"实际 model.architecture={m.architecture!r}")
    if bool(spk.allow_partial_load) or bool(spk.allow_random_init):
        raise ValueError("[speaker.config] pretrained_external 禁止 allow_partial_load/allow_random_init")
    if not bool(spk.pretrained_required):
        raise ValueError("[speaker.config] pretrained_external 要求 pretrained_required=true")

    if str(fe.type) != "kaldi_fbank" or int(fe.num_mel_bins) != 80:
        raise ValueError(f"[speaker.config] frontend 必须为 kaldi_fbank/80 维，实际 {fe.type}/{fe.num_mel_bins}")
    if int(fe.sample_rate) != 16000:
        raise ValueError(f"[speaker.config] frontend.sample_rate 必须为 16000，实际 {fe.sample_rate}")
    if float(fe.dither) != 0.0:
        raise ValueError(f"[speaker.config] frontend.dither 必须为 0.0，实际 {fe.dither}")
    if not bool(fe.mean_normalization):
        raise ValueError("[speaker.config] frontend.mean_normalization 必须为 true（上游逐频带减均值口径）")
    if bool(fe.reuse_svs_mel):
        raise ValueError("[speaker.config] frontend.reuse_svs_mel 必须为 false：24k SVS mel 与 16k Kaldi FBank 非同一特征域")
    if str(fe.input) != "waveform":
        raise ValueError(f"[speaker.config] frontend.input 必须为 waveform，实际 {fe.input!r}")

    dim = int(m.embedding_size)
    if dim != IDENTITY_EMBEDDING_DIM:
        raise ValueError(f"[speaker.config] model.embedding_size 必须为 {IDENTITY_EMBEDDING_DIM}，实际 {dim}")
    if int(m.feat_dim) != 80:
        raise ValueError(f"[speaker.config] model.feat_dim 必须为 80，实际 {m.feat_dim}")
    if int(cache.dim) != dim:
        raise ValueError(f"[speaker.config] cache.dim={cache.dim} 与 embedding_size={dim} 不一致")
    if int(adapter.dim) != dim:
        raise ValueError(f"[speaker.config] domain_adapter.dim={adapter.dim} 与 embedding_size={dim} 不一致")
    if not bool(spk.cache.enabled):
        raise ValueError("[speaker.config] pretrained_external 需要 cache.enabled=true（训练读预计算 embedding）")

    if not bool(bridge.enabled):
        raise ValueError("[speaker.config] identity_bridge.enabled 必须为 true（192→spk_dim 接口契约）")
    if int(bridge.input_dim) != dim:
        raise ValueError(f"[speaker.config] identity_bridge.input_dim={bridge.input_dim} != {dim}")
    spk_dim = int(cfg.model.spk_dim)
    if int(bridge.output_dim) != spk_dim:
        raise ValueError(
            f"[speaker.config] identity_bridge.output_dim={bridge.output_dim} 必须等于 model.spk_dim={spk_dim}")
    if int(inj.speaker_dim) != spk_dim:
        raise ValueError(f"[speaker.config] injection.speaker_dim={inj.speaker_dim} 必须等于 model.spk_dim={spk_dim}")
    if str(bridge.type) != "isometric_residual":
        raise ValueError(f"[speaker.config] identity_bridge.type 必须为 isometric_residual，实际 {bridge.type!r}")
    if int(bridge.rank) <= 0:
        raise ValueError("[speaker.config] identity_bridge.rank 必须为正整数")
    if float(bridge.max_delta_norm) <= 0.0:
        raise ValueError("[speaker.config] identity_bridge.max_delta_norm 必须为正")

    # 方案硬约束：身份编码器不得进入乐谱/时长/F0 控制轨（仅允许低块 FiLM 与高支路 Adapter）。
    for flag in ("inject_score_encoder", "inject_timing", "inject_duration_head", "inject_physical_f0"):
        if bool(inj.get(flag, False)):
            raise ValueError(f"[speaker.config] injection.{flag}=true 违反方案约束：身份条件不得修改控制轨")
    if str(inj.get("high_adapter_position", "after_high_branch")) != "after_high_branch":
        raise ValueError("[speaker.config] injection.high_adapter_position 必须为 after_high_branch")
    return spk


def load_weights_lock(cfg_or_path) -> dict:
    """读取 speaker 权重 lock JSON。接受 cfg 或路径字符串。"""
    if isinstance(cfg_or_path, str):
        p = resolve_repo_path(cfg_or_path)
    else:
        spk = validate_speaker_config(cfg_or_path)
        if spk.route != ROUTE_PRETRAINED:
            return {}
        p = resolve_repo_path(spk.model.weights_lock)
    if not p or not os.path.isfile(p):
        raise FileNotFoundError(f"[speaker.lock] 缺少权重锁定文件: {p}")
    with open(p, "r", encoding="utf-8") as fh:
        lock = json.load(fh)
    if not isinstance(lock, dict):
        raise ValueError(f"[speaker.lock] 格式错误（应为 dict）: {p}")
    return lock


def verify_weight_file(cfg, require_file: bool = True) -> dict:
    """校验权重文件存在且 SHA256 与 lock 一致；返回指纹信息。

    - ``require_file=False`` 时文件缺失返回 ``exists=False``，不抛错（合成/smoke 用）。
    - 文件存在但 SHA256 与 lock 不一致：始终抛 RuntimeError。
    """
    spk = validate_speaker_config(cfg)
    if spk.route != ROUTE_PRETRAINED:
        raise ValueError("[speaker.lock] legacy 路线不校验外部身份权重")
    backend = str(spk.backend)
    lock_path = resolve_repo_path(spk.model.weights_lock)
    if not lock_path or not os.path.isfile(lock_path):
        raise FileNotFoundError(f"[speaker.lock] 缺少权重锁定文件: {lock_path}")
    with open(lock_path, "r", encoding="utf-8") as fh:
        lock = json.load(fh)
    if not isinstance(lock, dict):
        raise ValueError(f"[speaker.lock] 格式错误（应为 dict）: {lock_path}")
    entry = lock.get(backend)
    if entry is None:
        raise RuntimeError(f"[speaker.lock] lock 文件缺少后端 {backend!r} 条目")
    for key_cfg, key_lock in (("id", "model_id"), ("revision", "revision")):
        want = entry.get(key_lock)
        got = spk.model.get(key_cfg)
        if want is not None and str(want) != str(got):
            raise RuntimeError(f"[speaker.lock] {key_lock} 不一致: lock={want!r} config={got!r}")
    path = resolve_repo_path(spk.model.checkpoint)
    if not path or not os.path.isfile(path):
        if require_file:
            raise FileNotFoundError(f"[speaker.lock] 权重文件不存在: {path}")
        return {"exists": False, "path": path, "sha256": entry.get("sha256"),
                "bytes": entry.get("bytes"), "lock_entry": entry}
    digest = sha256_file(path)
    expected = str(entry.get("sha256", "")).strip().lower()
    if not expected:
        raise RuntimeError(f"[speaker.lock] {backend} lock 条目缺少 sha256")
    if digest != expected:
        raise RuntimeError(
            f"[speaker.lock] {backend} 权重 SHA256 不匹配: file={digest} lock={expected}")
    size = os.path.getsize(path)
    if entry.get("bytes") is not None and int(entry["bytes"]) != size:
        raise RuntimeError(f"[speaker.lock] {backend} 权重大小不匹配: file={size} lock={entry['bytes']}")
    return {"exists": True, "path": path, "sha256": digest, "bytes": size, "lock_entry": entry}


def read_3dspeaker_commit() -> str | None:
    p = os.path.join(REPO_ROOT, "config", "3dspeaker.commit")
    if not os.path.isfile(p):
        return None
    with open(p, "r", encoding="utf-8") as fh:
        s = fh.read().strip()
    return s or None


def speaker_contract(cfg) -> dict:
    """生成写入 checkpoint metadata 的身份契约（只含可比较的稳定字段）。"""
    spk = validate_speaker_config(cfg)
    if spk.route == ROUTE_LEGACY:
        return {"schema_version": CACHE_SCHEMA_VERSION, "route": ROUTE_LEGACY,
                "spk_dim": int(cfg.model.spk_dim)}
    info = verify_weight_file(cfg, require_file=False)
    adapter_on = bool(spk.domain_adapter.enabled)
    adapter_ckpt = resolve_repo_path(spk.domain_adapter.get("checkpoint"))
    adapter_sha = (sha256_file(adapter_ckpt)
                   if adapter_on and adapter_ckpt and os.path.isfile(adapter_ckpt) else None)
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "route": ROUTE_PRETRAINED,
        "backend": str(spk.backend),
        "model_id": str(spk.model.id),
        "revision": str(spk.model.revision),
        "weight_sha256": info.get("sha256"),
        "source_commit": read_3dspeaker_commit(),
        "frontend_version": FRONTEND_VERSION,
        "embedding_dim": int(spk.model.embedding_size),
        "spk_dim": int(cfg.model.spk_dim),
        "dtype": "float32",
        "normalization": "l2",
        "dither": 0.0,
        "mean_normalization": True,
        "bridge_version": IDENTITY_BRIDGE_VERSION,
        "bridge": {
            "input_dim": int(spk.identity_bridge.input_dim),
            "output_dim": int(spk.identity_bridge.output_dim),
            "rank": int(spk.identity_bridge.rank),
            "max_delta_norm": float(spk.identity_bridge.max_delta_norm),
        },
        "domain_adapter": {
            "enabled": adapter_on,
            "version": DOMAIN_ADAPTER_VERSION if adapter_on else None,
            "sha256": adapter_sha,
        },
    }


# checkpoint 恢复时必须一致的契约字段（培训中途换权重/换特征域必须拒绝）。
CONTRACT_KEYS = ("route", "backend", "model_id", "revision", "weight_sha256",
                 "frontend_version", "embedding_dim", "spk_dim", "bridge_version",
                 "domain_adapter")


def check_identity_contract(saved, expected, context: str = "ckpt") -> None:
    """比较 checkpoint 记录的身份契约与当前配置；不一致抛 RuntimeError。"""
    if not isinstance(saved, dict):
        raise RuntimeError(
            f"[{context}][FATAL] checkpoint 缺少 identity_contract（多为 legacy 自监督 "
            "spk_encoder checkpoint）；pretrained_external 路线拒绝直接恢复。"
            "若只需复用声学主干做 S0 初始化，请显式使用 --init-backbone-from <ckpt>，"
            "或 --overrides speaker.route=legacy 回到旧路线。")
    diffs = []
    for k in CONTRACT_KEYS:
        sv, ev = saved.get(k), expected.get(k)
        if k == "domain_adapter":
            sv = bool((sv or {}).get("enabled")) if isinstance(sv, dict) else bool(sv)
            ev = bool((ev or {}).get("enabled")) if isinstance(ev, dict) else bool(ev)
        if sv != ev:
            diffs.append(f"{k}: ckpt={sv!r} current={ev!r}")
    if diffs:
        raise RuntimeError(
            f"[{context}][FATAL] identity_contract 不匹配: " + "; ".join(diffs)
            + "。更换身份编码器/权重/FBank 口径后旧 checkpoint 不可直接恢复；"
              "若需只复用声学主干请用 --init-backbone-from 显式声明。")
