"""合成特征：形状与真实流程一致，仅用于 smoke / 单测，不用于训练生产模型。

acoustic 为 80 维 log-mel(dB)（VAE-SiFiGAN 输入域，均值约 -50、尺度约 13）；
mcep/bap 仅作审计/控制反演标签保留，不进重建损失。
"""
from __future__ import annotations

import numpy as np

from .control_inversion import CONTROL_DIM
from .phone_vocab import FIRST_FREE_ID, PAU_ID
from svs.utils.duration import frames_to_ms


def synthesize_batch_numpy(cfg, rng: np.random.RandomState | None = None, item: int = 0):
    rng = rng or np.random.RandomState(item)
    T = cfg.data.max_frames
    T2 = T * cfg.model.ds_factor
    L = 10
    n_mels = cfg.audio.n_mels

    # 音素/乐谱：时长和为 T（帧），音高 55-80 MIDI
    dur = rng.randint(2, 7, size=L).astype(np.float32)
    dur = dur * (T / dur.sum())
    dur = np.maximum(1, np.round(dur)).astype(np.float32)
    # 保证总和恰为 T 且每个 >=1：从最大元素加减余量，避免 dur[-1] 变负
    # （小 max_frames 时旧写法 dur[-1] += T-sum 会产生负 repeat，np.repeat 抛错）。
    while int(dur.sum()) > T:
        i = int(np.argmax(dur))
        if dur[i] <= 1:
            break
        dur[i] -= 1
    while int(dur.sum()) < T:
        dur[int(np.argmax(dur))] += 1
    phn = rng.randint(FIRST_FREE_ID, max(FIRST_FREE_ID + 1, cfg.data.n_phonemes), size=L).astype(np.int64)
    phn[0] = PAU_ID                       # 有时长的停顿用 PAU，不再占用 PAD=0
    pitch = rng.uniform(55, 80, size=L).astype(np.float32)
    pitch[phn == PAU_ID] = 0.0

    # F0：由音高展开得到，加入轻微抖动；部分帧清浊=0
    pitch_frames = np.repeat(pitch, dur.astype(int))[:T]
    if len(pitch_frames) < T:
        pitch_frames = np.pad(pitch_frames, (0, T - len(pitch_frames)))
    f0_50 = np.where(
        pitch_frames > 0, 440.0 * 2.0 ** ((pitch_frames - 69.0) / 12.0) * (1 + 0.01 * rng.randn(T)), 0.0
    ).astype(np.float32)
    voicing_50 = (f0_50 > 0).astype(np.float32)
    f0 = np.repeat(f0_50, cfg.model.ds_factor)[:T2].astype(np.float32)
    voicing = np.repeat(voicing_50, cfg.model.ds_factor)[:T2].astype(np.float32)

    # 重建目标：feat_dim(=80) 维 log-mel(dB)，200Hz；量级对齐 VAE-SiFiGAN
    # checkpoint 的 logmsp_mean≈-49.5 / scale≈13.7，仅校验形状/损失，不代表真实分布。
    feat_dim = int(getattr(cfg.model, "feat_dim", cfg.model.mcep_dim + cfg.model.bap_dim))
    # 尾部裁剪到 VAE 的 dB 上界（约 -1.8，与真实 log-mel 口径一致）
    acoustic = np.clip(rng.randn(feat_dim, T2) * 13.0 - 50.0, -140.0, -1.8).astype(np.float32)  # [80, T200] dB
    if acoustic.shape[0] != feat_dim:
        raise ValueError(f"synthetic acoustic 维度 {acoustic.shape[0]} != feat_dim {feat_dim}")
    # mcep/bap 仍造（审计/控制反演标签，不进重建），维度走审计字段，与重建
    # feat_dim=80 / bap_dim=0 解耦；缺省回退旧字段以兼容老配置。
    mcep_dim = int(getattr(cfg.model, "audit_mcep_dim", cfg.model.mcep_dim))
    bap_dim = int(getattr(cfg.model, "audit_bap_dim", cfg.model.bap_dim))
    mcep = np.cumsum(rng.randn(mcep_dim, T2).astype(np.float32) * 0.05, axis=1) * 0.5
    bap = np.abs(rng.randn(bap_dim, T2).astype(np.float32)) * 0.1

    # mel 仅保留给参考音色编码与审计可视化，不参与重建
    mel = rng.randn(n_mels, T2).astype(np.float32) * 0.5
    ref_mel = rng.randn(n_mels, 16).astype(np.float32) * 0.5
    ssl_units = rng.randint(0, cfg.data.ssl_vocab, size=T).astype(np.int64)
    ssl_pooled = rng.randn(cfg.model.d_model, T).astype(np.float32) * 0.2

    # 全量200Hz：边界标签在 200Hz（T2）上构造，radius 按 ds 放大。
    boundary = np.zeros(T2, dtype=np.float32)
    r = int(cfg.model.boundary_radius) * cfg.model.ds_factor
    for e in np.cumsum(dur * cfg.model.ds_factor)[:-1].astype(int):
        boundary[max(0, e - r): min(T2, e + r + 1)] = 1.0

    reliable = np.ones(T, dtype=np.float32)
    reliable[: min(3, T)] = 0.0
    reliable[-min(3, T):] = 0.0

    # 真实声码器训练所需的波形目标（由 F0 合成的简易谐波信号，仅用于 smoke）
    Taudio = T2 * cfg.audio.hop_length
    f0_audio = np.repeat(f0, cfg.audio.hop_length)[:Taudio]
    phase = np.cumsum(2 * np.pi * f0_audio / float(cfg.audio.sample_rate))
    wav = (0.3 * np.sin(phase) + 0.1 * np.sin(2 * phase)).astype(np.float32)

    # 控制量（路径 A 反演）：合成数据用确定性曲线，仅保证字段/形状与真实流程一致供 smoke。
    # 用与真实反演同构的物理量（bap 均值、mcep 分带能量、C0），不伪造随机语义分。
    ds = int(cfg.model.ds_factor)
    def _pool(x):
        n = len(x) // ds
        return np.asarray(x[:n * ds], dtype=np.float32).reshape(n, ds).mean(1)

    # 审计 bap 恒为 audit_bap_dim（默认 3）维真实特征，气声控制直接取其均值，
    # 不再用零代理；亮度控制取自审计 mcep 的高阶带 [25:40]。
    controls_raw = np.zeros((CONTROL_DIM, T), dtype=np.float32)
    controls_raw[0] = np.tanh(_pool(mcep[1] - mcep[2]))                  # tension 代理
    controls_raw[1] = _pool(np.abs(bap).mean(axis=0))                     # breathiness
    controls_raw[2] = _pool(np.abs(mcep[25:40]).sum(0)) / (_pool(np.abs(mcep[1:40]).sum(0)) + 1e-6)
    controls_raw[3] = 0.1 * (np.sin(np.arange(T) * 0.3) + 1)             # vib_depth 代理
    controls_raw[4] = 0.5 * np.ones(T, dtype=np.float32)                 # vib_rate 代理
    controls_raw[5] = _pool(mcep[0])                                     # energy

    semi = 69.0 + 12.0 * np.log2(f0_50[f0_50 > 0].mean() / 440.0) if (f0_50 > 0).any() else 60.0
    mora_rate = 1.0 / max(1e-3, float(dur.mean() / cfg.data.frame_rate))
    bucket = "high_fast" if semi >= 67 and mora_rate >= 6.0 else ("high" if semi >= 67 else "mid")

    return {
        "wav": wav,
        "valid_len": np.array(T2, dtype=np.int64),  # 有效 mel 帧数（200Hz），用于损失 mask
        "bucket": bucket,
        "acoustic": acoustic,
        "mcep": mcep,
        "bap": bap,
        "controls_raw": controls_raw,
        "controls": np.clip(controls_raw, 0.0, 1.0).astype(np.float32),
        "f0_baseline": f0,
        "bap_voiced_mean": np.abs(bap).mean(axis=0).astype(np.float32),
        "vib_residual_cents": np.zeros(T2, dtype=np.float32),
        "mel": mel,
        "f0": f0,
        "voicing": voicing,
        "f0_50": f0_50,
        "voicing_50": voicing_50,
        "ssl_units": ssl_units,
        "phn_id": phn,
        # 批4a：时长落盘/数据出口统一用 ms（dur_unit="ms"）；读取端经
        # normalize_phn_dur 转回 50Hz 帧，模型/展开仍按帧，等价旧行为。
        "phn_dur": frames_to_ms(dur),
        "dur_unit": "ms",
        "note_pitch": pitch,
        "ref_mel": ref_mel,
        "ssl_pooled": ssl_pooled,
        "boundary": boundary,
        "reliable": reliable,
        "spk_id": np.array(rng.randint(0, cfg.data.num_speakers), dtype=np.int64),
    }
