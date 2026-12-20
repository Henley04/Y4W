"""RenderPlan：确定性乐谱执行器的冻结契约（专家意见 E1-01）。

设计决策（拍板）：**输入张量即 plan**。本系统没有可变的运行时渲染状态——乐谱
条件（音素序列/200Hz 时长/谱面音高/F0 权限/事件）以不可变张量契约进入模型，
`expand_hard_200hz` + `frame_owner_200` 做 200Hz 硬时间索引展开（不经覆盖率混合），
`limit_f0_residual(strict)` 保证谱面 F0 逐位等于输入。`RenderPlan` 把这一契约
封装为**不可变、可验证**的对象，供部署前门与单元测试固化以下不变量：

1. 计划长度 == sum(round(phn_dur_200Hz))（音素时长以 ms 落盘、读取转 200Hz 帧）。
2. 锁定时间 0 误差：帧归属音素边界 [round(cum_{i-1}), round(cum_i)) 与计划逐帧一致；
   修改单个音素时长只平移其后边界，其前帧的归属/起点/终点逐位不变（编辑局部性）。
3. 严格 F0 0 cents：`f0_mode=strict` 下输出 F0 逐位等于谱面音高（limit_f0_residual）。
4. 音高不经过覆盖率混合：rest↔note 边界帧只取音素值，无中间音高帧。
5. 输出长度 == 计划长度（声学/波形域按 hop=120 换算）。

用户锁定（locked）的音符/音素时间不得被网络更改：本契约把 phn_dur/note_pitch 视为
**只读输入**；网络的 dur_head/f0_head 仅在 use_pred_dur/use_pred_f0 为真的「预测」
批次里产生替代条件，locked 批次（部署/严格模式）恒用计划值。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .timing import frame_owner_200, expand_hard_200hz, frames_to_200
from .score_encoder import limit_f0_residual, F0_MODE_CENTS


@dataclass(frozen=True)
class RenderPlan:
    """不可变乐谱渲染计划（输入张量即 plan 的冻结封装）。

    所有张量首维为 batch B；音素级张量长度 L，帧级由 dur_frames200 派生。
    - phn_id:        [B, L]  音素 ID（PAD=0/SIL=1/PAU=2/...，普通≥6）
    - dur_frames200: [B, L]  200Hz 帧时长（由 ms 经 frames_to_200 转换；只读）
    - note_pitch:    [B, L]  谱面音高（MIDI，float；0=无音高）
    - f0_mode:       'strict'|'assisted'|'natural'（F0 权限，cents 上限见 F0_MODE_CENTS）
    - valid_mask:    [B, L]  可选，True=有效音素（False 不计入计划长度）
    """

    phn_id: torch.Tensor
    dur_frames200: torch.Tensor
    note_pitch: torch.Tensor
    f0_mode: str = "strict"
    valid_mask: Optional[torch.Tensor] = None

    def __post_init__(self):
        if self.f0_mode not in F0_MODE_CENTS:
            raise ValueError(f"RenderPlan.f0_mode 非法: {self.f0_mode!r}"
                             f"（可选 {sorted(F0_MODE_CENTS)}）")
        # 不可变：frozen dataclass 禁止属性赋值；张量本身只读使用（不 inplace）。
        if self.dur_frames200.shape != self.phn_id.shape:
            raise ValueError(f"phn_id {tuple(self.phn_id.shape)} 与 dur "
                             f"{tuple(self.dur_frames200.shape)} 形状不一致")
        if self.note_pitch.shape != self.phn_id.shape:
            raise ValueError(f"phn_id {tuple(self.phn_id.shape)} 与 note_pitch "
                             f"{tuple(self.note_pitch.shape)} 形状不一致")
        if (self.dur_frames200 < 0).any():
            raise ValueError("RenderPlan 含负时长（契约：时长非负）")

    # ---- 1. 计划长度 ----
    def total_frames(self) -> int:
        """计划总帧数 = sum(round(dur_200Hz))（有效音素）。"""
        d = self.dur_frames200.float()
        if self.valid_mask is not None:
            d = torch.where(self.valid_mask.to(torch.bool), d.clamp_min(0.0),
                            torch.zeros_like(d))
        else:
            d = d.clamp_min(0.0)
        return int(d.sum(dim=1).round().max().item())

    def frame_owner(self):
        """200Hz 硬时间索引：owner/start/end/frame_valid（与模型同一路径）。"""
        return frame_owner_200(self.dur_frames200, valid_mask=self.valid_mask)

    def expand_pitch(self):
        """谱面音高硬展开到 200Hz（不经覆盖率混合）。返回 [B, T] MIDI。"""
        h50 = self.note_pitch.unsqueeze(-1)  # [B,L,1]
        out = expand_hard_200hz(h50, self.dur_frames200, valid_mask=self.valid_mask)
        return out.squeeze(-1)

    # ---- 3. 严格 F0 ----
    def strict_f0_hz(self):
        """strict 模式下逐帧 F0(Hz)：逐位等于谱面音高（0 cents 偏移）。"""
        if self.f0_mode != "strict":
            raise ValueError(f"strict_f0_hz 仅适用 f0_mode=strict（当前 {self.f0_mode}）")
        pitch_frames = self.expand_pitch()
        # base_hz 由 MIDI 换算；limit_f0_residual(max_cents=0) 直接返回 base。
        base = torch.where(pitch_frames > 0,
                           440.0 * 2.0 ** ((pitch_frames - 69.0) / 12.0),
                           torch.zeros_like(pitch_frames))
        return base

    def limit_f0(self, f0):
        """把任意 f0 按本计划 f0_mode 钳制（strict=0 cents 恒等谱面）。"""
        pitch_frames = self.expand_pitch()
        max_cents = F0_MODE_CENTS[self.f0_mode]
        out, base = limit_f0_residual(f0, pitch_frames, max_cents)
        return out, base

    # ---- 5. 输出长度 ----
    def output_samples(self, hop: int = 120) -> int:
        """波形域输出长度（样本）= 计划帧数 * hop。"""
        return self.total_frames() * int(hop)

    def assert_length(self, actual_frames: int, hop: int = 120):
        """断言实际输出帧数/样本数与计划一致（部署前门用）。"""
        exp_frames = self.total_frames()
        if int(actual_frames) != exp_frames:
            raise AssertionError(f"输出长度 {actual_frames} 帧 != 计划 {exp_frames} 帧")
        return True

def split_phrase_spans(phn_id, dur_frames200, frame_rate: float = 200.0,
                       min_pause_sec: float = 0.25, user_breaks=None):
    """确定性乐句分段（第四轮专家建议：乐句即独立渲染单元）。

    在真实静音/换气（PAU/SIL/BR，且单音素时长 >= min_pause_sec）之后切分；
    `user_breaks` 为强制切点（0-based phone index，切在该音素之前，只在音素
    边界切、绝不切入音素内部）。分句只依赖谱面音素时长，不由模型/音频内容决定。
    返回 [(start_phone_idx, end_phone_idx), ...]（覆盖全部有效音素）；全零时长返回 []。
    """
    import numpy as np
    from svs.data.phone_vocab import PAU_ID, SIL_ID, BR_ID

    def _to_np(x):
        if hasattr(x, "detach"):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    phn = _to_np(phn_id).reshape(-1)
    dur = np.asarray(_to_np(dur_frames200), dtype=np.float64).reshape(-1)
    L = min(len(phn), len(dur))
    if L == 0:
        return []
    valid_idx = np.where(dur[:L] > 0)[0]
    if valid_idx.size == 0:
        return []
    L = int(valid_idx[-1]) + 1
    min_pause = float(min_pause_sec) * float(frame_rate)
    ub = set()
    for x in (user_breaks or []):
        xi = int(x)
        if 0 < xi < L:
            ub.add(xi)
    spans, start, has_content = [], 0, False
    for i in range(L):
        p = int(phn[i])
        d = float(dur[i])
        if d <= 0:
            continue
        is_pause = p in (PAU_ID, SIL_ID, BR_ID)
        if not is_pause:
            has_content = True
        force = (i + 1) in ub
        if ((is_pause and d >= min_pause and has_content) or force):
            spans.append((start, i + 1))
            start = i + 1
            has_content = False
    if start < L or not spans:
        spans.append((start, L))
    return spans
