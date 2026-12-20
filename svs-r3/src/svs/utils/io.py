"""Checkpoint 保存/加载与 RNG 固定。"""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_ckpt(path, model, optimizer=None, step=0, extra=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    extra = dict(extra or {})
    # V2 身份路线：checkpoint 必须记录身份契约（backend/revision/weight_sha256/
    # frontend_version/bridge_version/spk_dim），恢复时不一致直接拒绝（方案 §27）。
    contract = getattr(model, "identity_contract", None)
    if contract is not None and "identity_contract" not in extra:
        extra["identity_contract"] = contract
    payload = {
        "model": model.state_dict(),
        "step": step,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "extra": extra,
    }
    torch.save(payload, path)
    return path


def load_ckpt(path, model, optimizer=None, strict=True, payload=None):
    # 第八轮 F18：本函数读的是本项目自产 checkpoint（payload 含 "model"/"extra"
    # 等 dict/str/元数据），必须 weights_only=False；外部不可信权重走
    # speaker_encoder.load_pretrained（weights_only=True）或 vae_vocoder（已 True）。
    # payload：调用方已加载好的同一 payload 可传入复用（避免二次读盘，如 80MB
    # base 权重）；缺省时自行加载。行为与旧版逐位一致。
    if payload is None:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    incompatible = model.load_state_dict(payload["model"], strict=strict)
    if not strict:
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        if missing or unexpected:
            print(
                f"[warn] checkpoint 与当前模型不完全匹配：missing={len(missing)} unexpected={len(unexpected)}"
            )
            if missing:
                print("[warn] 缺失键（将随机初始化）:", missing[:8])
            if unexpected:
                print("[warn] 多余键（已忽略）:", unexpected[:8])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    return payload.get("step", 0), payload.get("extra", {})
