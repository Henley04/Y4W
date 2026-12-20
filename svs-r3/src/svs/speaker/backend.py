"""冻结预训练身份编码器后端（3D-Speaker：ERes2NetV2 / CAM++ / ECAPA-TDNN）。

硬契约（方案 §八）：
* 权重缺失、键不匹配、size mismatch → 直接报错，**禁止**部分加载、键名模糊匹配、
  随机初始化回退；
* 16 kHz 80 维 Kaldi FBank（`dither=0`、逐频带减时间均值），绝不接收 24 kHz VAE mel；
* 输出 192 维并做 L2 归一化；推理期冻结（`requires_grad=False`、`train()` 不切 BN 训练态）。
"""
from __future__ import annotations

import hashlib
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fbank import kaldi_fbank
from .config import (
    FRONTEND_VERSION,
    REPO_ROOT,
    ROUTE_PRETRAINED,
    resolve_repo_path,
    sha256_file,
    validate_speaker_config,
    verify_weight_file,
)

THIRD_PARTY_3DSPEAKER = os.path.join(REPO_ROOT, "third_party", "3D-Speaker")

try:
    from torchaudio.compliance import kaldi as _kaldi  # type: ignore
    _HAS_TORCHAUDIO = True
except Exception:                                     # 环境相关：DCU 定制 torch 无配套 torchaudio
    _kaldi = None
    _HAS_TORCHAUDIO = False

# 构造参数与上游 speakerlab/bin/infer_sv.py 及文档 §3 对齐。
BACKEND_SPECS = {
    "eres2netv2": {
        "model_id": "iic/speech_eres2netv2_sv_zh-cn_16k-common",
        "revision": "v1.0.1",
        "filename": "pretrained_eres2netv2.ckpt",
        "architecture": "ERes2NetV2",
        "embedding_size": 192,
        "ctor": {
            "feat_dim": 80,
            "embedding_size": 192,
            "m_channels": 64,
            "baseWidth": 26,
            "scale": 2,
            "expansion": 2,
            "num_blocks": [3, 4, 6, 3],
            "pooling_func": "TSTP",
            "two_emb_layer": False,
        },
    },
    "campplus": {
        "model_id": "iic/speech_campplus_sv_zh_en_16k-common_advanced",
        "revision": "v1.0.0",
        "filename": "campplus_cn_en_common.pt",
        "architecture": "CAMPPlus",
        "embedding_size": 192,
        "ctor": {"feat_dim": 80, "embedding_size": 192},
    },
    "ecapa_eval": {
        "model_id": "iic/speech_ecapa-tdnn_sv_en_voxceleb_16k",
        "revision": "v1.0.1",
        "filename": "ecapa_tdnn.bin",
        "architecture": "ECAPA_TDNN",
        "embedding_size": 192,
        "ctor": {
            "input_size": 80,
            "lin_neurons": 192,
            "channels": [1024, 1024, 1024, 1024, 3072],
        },
    },
}


def ensure_3dspeaker_on_path() -> str:
    """把 vendored third_party/3D-Speaker 加入 sys.path（幂等）。"""
    if not os.path.isdir(os.path.join(THIRD_PARTY_3DSPEAKER, "speakerlab")):
        raise RuntimeError(
            f"[speaker.backend] 缺少 third_party/3D-Speaker（期望 {THIRD_PARTY_3DSPEAKER}/speakerlab）；"
            "请确认已按固定 commit 检出（见 config/3dspeaker.commit）")
    if THIRD_PARTY_3DSPEAKER not in sys.path:
        sys.path.insert(0, THIRD_PARTY_3DSPEAKER)
    return THIRD_PARTY_3DSPEAKER


def build_encoder(name: str) -> nn.Module:
    """按上游原始构造参数构建未加载权重的身份网络。"""
    name = str(name).strip().lower()
    ensure_3dspeaker_on_path()
    if name == "eres2netv2":
        from speakerlab.models.eres2net.ERes2NetV2 import ERes2NetV2
        return ERes2NetV2(
            feat_dim=80,
            embedding_size=192,
            m_channels=64,
            baseWidth=26,
            scale=2,
            expansion=2,
            num_blocks=[3, 4, 6, 3],
            pooling_func="TSTP",
            two_emb_layer=False,
        )
    if name == "campplus":
        from speakerlab.models.campplus.DTDNN import CAMPPlus
        return CAMPPlus(feat_dim=80, embedding_size=192)
    if name == "ecapa_eval":
        from speakerlab.models.ecapa_tdnn.ECAPA_TDNN import ECAPA_TDNN
        return ECAPA_TDNN(
            input_size=80,
            lin_neurons=192,
            channels=[1024, 1024, 1024, 1024, 3072],
        )
    raise ValueError(f"[speaker.backend] 不支持的身份编码器: {name!r}（支持 {sorted(BACKEND_SPECS)}）")


def extract_fbank_16k(wav) -> torch.Tensor:
    """16 kHz 单声道波形 → 80 维 Kaldi FBank（逐频带减时间均值），[T,80] float32。

    输入 ``wav`` 形如 ``[N]`` 或 ``[1,N]``。短于 1 秒 / 非有限值 / 近似静音直接报错。
    24 kHz SVS 的 80 维 log-mel 不是同一特征域，形状校验会直接拒绝 ``[80,T]``。
    """
    if not torch.is_tensor(wav):
        wav = torch.as_tensor(wav)
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    if wav.ndim != 2 or wav.shape[0] != 1:
        raise ValueError(f"[speaker.frontend] 期望单声道波形 [N] 或 [1,N]，实际 {tuple(wav.shape)}")
    wav = wav.detach().cpu().float().contiguous()
    if not torch.isfinite(wav).all():
        raise ValueError("[speaker.frontend] 波形含 NaN/Inf")
    if wav.shape[1] < 16000:
        raise ValueError(f"[speaker.frontend] 参考音频短于 1 秒（{wav.shape[1]} samples @16k）")
    rms = float(wav.square().mean().sqrt().item())
    if rms < 1e-5:
        raise ValueError(f"[speaker.frontend] 参考音频近似静音（RMS={rms:.2e}）")

    if _HAS_TORCHAUDIO:
        feat = _kaldi.fbank(wav, num_mel_bins=80, sample_frequency=16000, dither=0.0)
    else:
        # 部署镜像装不了配套 torchaudio 时走等价纯 torch 实现（见 svs/speaker/fbank.py）
        feat = kaldi_fbank(wav, num_mel_bins=80, sample_frequency=16000, dither=0.0)
    feat = feat - feat.mean(dim=0, keepdim=True)
    if feat.ndim != 2 or feat.shape[-1] != 80:
        raise RuntimeError(f"[speaker.frontend] FBank 形状异常: {tuple(feat.shape)}（期望 [T,80]）")
    if not torch.isfinite(feat).all():
        raise RuntimeError("[speaker.frontend] FBank 含 NaN/Inf")
    return feat.float()


class FrozenIdentityEncoder(nn.Module):
    """冻结的预训练身份编码器；输出 L2 归一化 192 维 embedding。"""

    def __init__(self, name: str, checkpoint: str, expected_sha256: str | None = None):
        super().__init__()
        self.name = str(name).strip().lower()
        spec = BACKEND_SPECS.get(self.name)
        if spec is None:
            raise ValueError(f"[speaker.backend] 不支持的身份编码器: {name!r}")
        self.output_dim = int(spec["embedding_size"])
        self.frontend_version = FRONTEND_VERSION
        if self.name == "eres2netv2":
            # 与配置文件其余字段保持一致性校验（权重构造口径唯一真源仍是 BACKEND_SPECS）
            self.net = build_encoder(self.name)
        else:
            self.net = build_encoder(self.name)

        if not checkpoint or not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"[speaker.backend] 身份编码器权重不存在: {checkpoint}")
        if expected_sha256 is not None:
            digest = sha256_file(checkpoint)
            if digest.lower() != str(expected_sha256).lower():
                raise RuntimeError(
                    f"[speaker.backend] 权重 SHA256 与 lock 不一致: file={digest} expected={expected_sha256}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        try:
            self.net.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                f"[speaker.backend] {self.name} 权重严格加载失败（missing/unexpected/size mismatch）：{exc}"
            ) from exc
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        """父模块调用 train() 时不得把冻结编码器/BN 切回训练态。"""
        super().train(False)
        return self

    @torch.no_grad()
    def encode_features(self, feat) -> torch.Tensor:
        """[T,80] 或 [B,T,80] FBank → [B,192] L2 归一化 embedding。"""
        if not torch.is_tensor(feat):
            feat = torch.as_tensor(feat)
        if feat.ndim == 2:
            feat = feat.unsqueeze(0)
        if feat.ndim != 3 or feat.shape[-1] != 80:
            raise ValueError(f"[speaker.backend] 期望 [B,T,80] FBank，实际 {tuple(feat.shape)}")
        device = next(self.net.parameters()).device
        emb = self.net(feat.to(device=device, dtype=torch.float32))
        if emb.ndim != 2 or emb.shape[1] != self.output_dim:
            raise RuntimeError(
                f"[speaker.backend] 期望输出 [B,{self.output_dim}]，实际 {tuple(emb.shape)}")
        emb = emb.float()
        if not torch.isfinite(emb).all():
            raise RuntimeError("[speaker.backend] 输出 embedding 含 NaN/Inf")
        if bool((emb.norm(dim=-1) < 1e-6).any()):
            raise RuntimeError("[speaker.backend] 输出 embedding 坍缩（范数为 0）")
        return F.normalize(emb, p=2, dim=-1, eps=1e-8)

    @torch.no_grad()
    def encode_16k(self, wav) -> torch.Tensor:
        """16 kHz 单声道波形 → [1,192] L2 归一化 embedding。"""
        return self.encode_features(extract_fbank_16k(wav))


def load_encoder_from_cfg(cfg, device: str | torch.device = "cpu",
                          verify: bool | None = None) -> FrozenIdentityEncoder:
    """按 cfg.speaker 配置构造并校验冻结身份编码器（供 22/24/08 使用）。"""
    spk = validate_speaker_config(cfg)
    if spk.route != ROUTE_PRETRAINED:
        raise ValueError("[speaker.backend] 仅 speaker.route=pretrained_external 可加载外部身份编码器")
    if verify is None:
        verify = True
    digest = None
    if verify:
        info = verify_weight_file(cfg, require_file=True)
        digest = info["sha256"]
    else:
        # 即使不校验文件哈希，仍读取 lock 里期望的 sha 以便传给 FrozenIdentityEncoder
        try:
            info = verify_weight_file(cfg, require_file=False)
        except Exception:
            info = {}
        digest = info.get("sha256")
    ckpt = resolve_repo_path(spk.model.checkpoint)
    enc = FrozenIdentityEncoder(str(spk.backend), ckpt, expected_sha256=digest)
    return enc.to(device)
