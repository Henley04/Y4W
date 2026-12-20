"""训练期数据增广（方案§4）：时长抖动 + pitch-bend。**默认且应保持关闭**。

⚠️ 语义警告（2026-12-08 审查 P1，务必先读）：

这两种增广都是「扰动条件、目标不动」，本质是在训练**不变性**，与本产品
「严格遵循乐谱指令」的第一目标直接冲突：

- ``pitch_bend_semi``：条件（note_pitch/F0 骨架）整体平移 ±半音，而声学目标
  mel 不搬移 → 教模型「±N 半音的音高差异可以忽略」。验收门要求 +50 cents
  编辑 → 实测偏移 50±5 cents；开启后该指标大概率被训掉。
- ``dur_jitter``：音素时长 ±N% 重分配、总长不变，mel 目标 onset 仍在原位 →
  教模型忽略该量级的时长编辑；G7 门要求 -30ms 音素 → onset 移动 30±5ms，
  与 ±20%×150ms 的抖动量级重合。

因此 **base.yaml 默认 ``augment_enabled: false``，且真实训练不建议开启**。
若确需为极短辅音鲁棒性启用，必须先满足启用前置条件：①幅度收小到不覆盖
验收编辑量级（建议 pitch_bend ≤ 0.5 半音、dur_jitter ≤ 0.1）；②开启后
**必须重跑 G6/G7 客观门并确认达标**，否则不得进入验收流程。把它称作标准
pitch-shift 增广是不准确的——标准做法应把条件和目标一起搬移（WORLD 重合成
移调 + 目标音频对应时移），这里并没有搬目标，故只是条件扰动。

实现约束（可控性优先，与上面的语义警告独立）：
- 只在 ``cfg.data.augment_enabled`` 开启时生效，默认关闭 → 既有行为逐位不变；
- 逐 item 用 ``seed + idx`` 派生独立 RandomState，可复现、与 DataLoader shuffle 解耦；
- **时长抖动**：各音素时长乘 [1-j, 1+j] 随机因子后重新归一化到原总和 —— 总帧数
  不变，故 f0/voicing/acoustic 的定长契约不被破坏，只改音素间相对时长分配；
  boundary 按新时长在 200Hz 重算（中心帧口径与 ``boundary_target_200`` 统一用
  round，避免 int 截断与 round 混用造成边界脱钩）。
- **pitch-bend**：note_pitch 有声音素加随机半音偏移 δ∈[-bend, bend]，同步
  f0/f0_50/f0_baseline 的有声帧 ×2^(δ/12)，使 F0 条件/辅助监督与谱面一致。
  声学目标 acoustic 不搬移（这是条件扰动，不是目标同步搬移，见上方警告）。
  清音帧（pitch<=0 或 f0=0）不动。

不变量（供反向门验证）：
- 抖动后 phn_dur 总和、长度、dtype 不变；boundary 长度不变、中心帧用 round；
- pitch-bend 后 |note_hz - f0| 的相对关系保持（两者同比例平移）；
- 全 0 配置（关闭）时返回的对象逐位不变。
"""
from __future__ import annotations

import numpy as np

_AUG_WARNED = False


def _warn_strictness_conflict(jitter, bend):
    """增广启用时一次性醒目告警：与严格遵循目标冲突，必须重跑 G6/G7 门。"""
    global _AUG_WARNED
    if _AUG_WARNED:
        return
    _AUG_WARNED = True
    import sys
    print(
        "\n[augment][WARNING] ⚠️ 训练增广已启用 "
        f"(dur_jitter={jitter}, pitch_bend_semi={bend})：\n"
        "  这两种增广是「扰动条件、目标不动」→ 训练不变性，与「严格遵循乐谱」目标冲突。\n"
        "  pitch-bend 会把 +50 cents 编辑门训掉；dur-jitter 会把 -30ms onset 门训掉。\n"
        "  启用前置条件：幅度收小(pitch_bend≤0.5, dur_jitter≤0.1)且验收前必须重跑 G6/G7 客观门。\n"
        "  详见 svs/data/augment.py 顶部语义警告。\n",
        file=sys.stderr,
    )


def _boundary_from_dur(dur200, total_frames, radius200):
    """生成 200Hz 边界标签——**单一真源**：直接调用训练/推理共用的
    ``boundary_target_200``，杜绝两套实现的口径漂移。

    子代理审查（P2）：曾各自用 numpy 复刻——augment 用 float64 cumsum，
    timing 用 float32，实测 2 万组随机 dur 中会在 .5 舍入边界给出不同中心
    （标签差 2 帧），且旧 ``astype(int)`` 是向零截断。既然边界标签语义只有
    一个，就只保留 timing 的实现：这里转成 float32 后委托它，返回 float32 numpy。
    """
    import torch
    from svs.models.timing import boundary_target_200
    d = torch.as_tensor(np.asarray(dur200, dtype=np.float32))
    out = boundary_target_200(d[None], total_frames, radius=radius200)[0]
    return out.numpy().astype(np.float32)


def apply_augmentations(item: dict, cfg, idx: int = 0) -> dict:
    """若启用增广，返回增广后的新 dict；否则原样返回入参（逐位不变）。"""
    d_cfg = getattr(cfg, "data", None)
    if d_cfg is None or not bool(getattr(d_cfg, "augment_enabled", False)):
        return item
    jitter = float(getattr(d_cfg, "dur_jitter", 0.0) or 0.0)
    bend = float(getattr(d_cfg, "pitch_bend_semi", 0.0) or 0.0)
    if jitter <= 0 and bend <= 0:
        return item
    _warn_strictness_conflict(jitter, bend)
    seed = int(getattr(cfg.train, "seed", 0)) if hasattr(cfg, "train") else 0
    rng = np.random.RandomState(seed * 100003 + int(idx) * 7919 + 17)
    out = dict(item)

    # ---- 时长抖动：音素间重分配，总帧数不变 ----
    if jitter > 0 and "phn_dur" in out:
        dur = np.asarray(out["phn_dur"], dtype=np.float64).copy()
        valid = dur > 0
        if valid.any() and dur.sum() > 0:
            total = dur.sum()
            factors = 1.0 + rng.uniform(-jitter, jitter, size=dur.shape)
            cand = dur * np.where(valid, factors, 1.0)
            cand = np.maximum(cand, 1e-3) * valid   # padding 音素保持 0
            if cand.sum() > 0:
                cand = cand * (total / cand.sum())  # 严格保持总时长
                dur_aug = np.where(valid, np.maximum(cand, 1e-3), 0.0).astype(np.float32)
                out["phn_dur"] = dur_aug
                # boundary 按新时长重算（200Hz）
                if "boundary" in out:
                    ds = int(getattr(cfg.model, "ds_factor", 4))
                    r = int(getattr(cfg.model, "boundary_radius", 1)) * ds
                    out["boundary"] = _boundary_from_dur(
                        dur_aug, np.asarray(out["boundary"]).shape[-1], r)

    # ---- pitch-bend：note_pitch 与 F0 骨架同步平移 ----
    if bend > 0 and "note_pitch" in out:
        pitch = np.asarray(out["note_pitch"], dtype=np.float32).copy()
        voiced_note = pitch > 0
        if voiced_note.any():
            # 每个 item 一个全局半音偏移（保持音程关系），落在 [-bend, bend]
            delta = float(rng.uniform(-bend, bend))
            ratio = 2.0 ** (delta / 12.0)
            pitch[voiced_note] = pitch[voiced_note] + delta
            out["note_pitch"] = pitch
            for key in ("f0", "f0_50", "f0_baseline"):
                if key in out:
                    f = np.asarray(out[key], dtype=np.float32).copy()
                    v = f > 0
                    f[v] = f[v] * ratio
                    out[key] = f
    return out
