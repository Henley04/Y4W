"""时长单位单一真源（批4a）。

约定：
- 磁盘 npz：`phn_dur` 以 **毫秒(ms)** 存储，并带 `dur_unit="ms"` 标记。
- 模型内部：自批4b 全量 200Hz 切换起，`normalize_phn_dur` 调用方传入
  `frame_rate=cfg.data.mel_frame_rate`（200Hz → 5ms/帧）；本模块默认值 50Hz
  仅为旧消费点（控制反演等 50Hz 语义）保留，模型主链已一律走 200Hz。
- 换算：1 帧 = 1000 / frame_rate ms（200Hz → 5ms，50Hz → 20ms）。

整数帧 → 整数 ms → 整数帧，在 float32 内逐位往返等价（G4a 门）。
新数据写 ms；旧数据（无 dur_unit 或 dur_unit="frames"）按帧读取，保持兼容。
"""
from __future__ import annotations

import numpy as np
import warnings

CONTENT_FRAME_RATE = 50.0
# 旧 npz（无 dur_unit）的 phn_dur 是 50Hz 帧值。若被 200Hz 主链直接当帧消费会静默
# 缩短 4×。模块级去重集合：同一文件只告警一次，避免每个 batch 刷屏。
_WARNED_LEGACY_DUR = set()


def frame_ms(frame_rate: float = CONTENT_FRAME_RATE) -> float:
    return 1000.0 / float(frame_rate)


def frames_to_ms(frames, frame_rate: float = CONTENT_FRAME_RATE):
    import numpy as np
    return np.asarray(frames, dtype=np.float32) * frame_ms(frame_rate)


def ms_to_frames(ms, frame_rate: float = CONTENT_FRAME_RATE):
    import numpy as np
    return np.asarray(ms, dtype=np.float32) / frame_ms(frame_rate)


def read_dur_unit(item) -> str:
    """从 dict/npz 读 dur_unit，兼容 numpy bytes / str / 缺省。"""
    unit = item.get("dur_unit", "frames") if hasattr(item, "get") else "frames"
    if isinstance(unit, bytes):
        unit = unit.decode("utf-8", errors="ignore")
    return str(unit)


def normalize_phn_dur(item: dict, frame_rate: float = CONTENT_FRAME_RATE) -> dict:
    """把 item 的 phn_dur 归一到 50Hz 帧（模型内部表示）。

    - dur_unit=="ms"：phn_dur(ms) -> 帧；标记 dur_unit="frames"。
    - 其他：原样视为帧（旧数据兼容）。
    返回新 dict，不修改入参。
    """
    unit = read_dur_unit(item)
    if "phn_dur" not in item:
        return item
    if unit == "frames":
        # 审查 P1-4（报告二）：无 dur_unit 的旧 npz 是 50Hz 帧值。主链 frame_rate=200
        # 时直接当 200Hz 帧消费会静默缩短 4×。这里不擅自改数值（需显式迁移），但必须
        # 醒目告警，让静默错误可见；同一来源只告警一次。
        if frame_rate > CONTENT_FRAME_RATE + 1e-6:
            src = str(item.get("feature_path", item.get("id", "<unknown>")))
            if src not in _WARNED_LEGACY_DUR:
                _WARNED_LEGACY_DUR.add(src)
                warnings.warn(
                    f"[duration] {src} 无 dur_unit（旧数据按 50Hz 帧解释），但主链 "
                    f"frame_rate={frame_rate:g}Hz：phn_dur 将被当 {frame_rate:g}Hz 帧消费，"
                    f"时长可能缩短 {frame_rate / CONTENT_FRAME_RATE:.0f}×。请先跑 "
                    f"scripts/migrate_dur_ms.py 迁移为 ms/dur_unit，或确认该数据已是目标帧率。",
                    RuntimeWarning, stacklevel=2,
                )
        return item
    d = dict(item)
    d["phn_dur"] = ms_to_frames(np.asarray(item["phn_dur"]), frame_rate)
    d["dur_unit"] = "frames"
    return d


def phn_dur_frames(item: dict, frame_rate: float = CONTENT_FRAME_RATE):
    """取 item 的 phn_dur（统一为帧）。用于反演等仍需帧单位的消费点。"""
    import numpy as np
    return np.asarray(normalize_phn_dur(item, frame_rate)["phn_dur"], dtype=np.float32)
