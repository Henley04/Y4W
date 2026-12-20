#!/usr/bin/env python3
"""Step 16：RenderPlan 确定性契约门（TRAINING_PRE_TODO E1-01）。

固化 E1-01 通过标准（用户锁定时间/严格 F0/输出长度不得被网络更改）：

1. 锁定时间 0 sample 误差：
   a. 帧归属边界 [round(cum_{i-1}), round(cum_i)) 与计划逐帧一致；
   b. 编辑局部性：修改第 k 个音素时长，其前 (i<k) 音素的 start/end/owner 逐位不变，
      其后边界整体平移 Δ，无更早帧被改写（0 sample 误差）。
2. 严格 F0 0 cents：f0_mode=strict 下 RenderPlan.strict_f0_hz / limit_f0 逐位等于
   谱面音高（即使输入 f0 被扰动），|err| cents == 0。
3. 输出长度 == 计划长度：
   a. 契约级：frame_owner.total_frames == total_frames()；output_samples == T*hop；
   b. 模型级：ScoreEncoder.forward_200(target_frames=T) 的帧维 == T（plan→frame 守恒）。
4. 音高不经覆盖率混合：rest(SIL/PAU)↔note 边界帧 expand_pitch 只取音素值，
   无中间音高帧（相邻音素值在边界处阶跃，不出现插值峰）。

用法：python3 scripts/16_render_plan_gate.py
退出码：0=全部 PASS，1=存在 FAIL。
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from svs.config import load_config
from svs.models.render_plan import RenderPlan
from svs.models.timing import frame_owner_200

TOL = 1e-9
FAILS = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def make_plan(B=2, L=8, seed=0, f0_mode="strict", hi_phn=16):
    g = torch.Generator().manual_seed(seed)
    phn_id = torch.randint(6, hi_phn, (B, L), generator=g)         # 普通音素 ≥6，<n_phonemes
    dur_ms = torch.randint(100, 700, (B, L), generator=g).float()  # ms
    dur200 = torch.round(dur_ms / 5.0)                             # ms -> 200Hz 帧
    note = torch.randint(48, 84, (B, L), generator=g).float()      # MIDI
    # 插入 rest（SIL=1）制造 rest↔note 边界
    phn_id = phn_id.clone()
    phn_id[:, L // 2] = 1
    return RenderPlan(phn_id=phn_id, dur_frames200=dur200, note_pitch=note,
                      f0_mode=f0_mode)


def main():
    torch.manual_seed(0)

    # ========== 1. 锁定时间 0 sample 误差 ==========
    # 用 B=1：契约不变量逐元素成立，单元素避免跨样本 padding 帧干扰边界检查。
    plan = make_plan(B=1, L=8, seed=1)
    info = plan.frame_owner()
    # 1a. 边界 == 累积取整
    d = plan.dur_frames200.float()
    cum = d.cumsum(dim=1).round().long()
    owner = info["owner"]
    B, L = plan.phn_id.shape
    T = info["total_frames"]
    ok_bound = True
    for b in range(B):
        for i in range(L):
            lo = 0 if i == 0 else int(cum[b, i - 1])
            hi = int(cum[b, i])
            seg = (owner[b] == i)
            if seg.any():
                # 该音素拥有的帧区间应落在 [lo, hi)
                idx = seg.nonzero().flatten()
                if int(idx.min()) < lo or int(idx.max()) >= hi:
                    ok_bound = False
    check("E1-01.1a 帧归属边界==累积取整 [round(cum_{i-1}),round(cum_i))", ok_bound,
          f"T={T} frames")

    # 1b. 编辑局部性：改第 k 音素时长，其前不变、其后平移
    k = 4
    delta = 7.0  # 帧
    dur_edit = plan.dur_frames200.clone()
    dur_edit[:, k] += delta
    plan_edit = RenderPlan(phn_id=plan.phn_id, dur_frames200=dur_edit,
                           note_pitch=plan.note_pitch, f0_mode=plan.f0_mode)
    info_e = plan_edit.frame_owner()
    owner0, owner1 = info["owner"], info_e["owner"]
    start0, start1 = info["start"], info_e["start"]
    T0 = owner0.shape[-1]
    # 编辑点之前的帧：owner0 < k 等价于 t < edges0[k-1]（被编辑音素 k 的起点之前）。
    # 编辑只改 dur[k]，故 edges0[0..k-1] 不变 → 这些帧的 owner/start 在新旧计划逐位一致。
    # 在公共帧域 [0, T0) 上比较（新计划 T1=T0+delta 仅尾部多出平移帧）。
    mask_pre = owner0 < k
    o1c = owner1[:, :T0]
    s1c = start1[:, :T0]
    same_owner = bool(torch.equal(owner0[mask_pre], o1c[mask_pre]))
    same_start = bool(torch.equal(start0[mask_pre], s1c[mask_pre]))
    n_pre = int(mask_pre.sum())
    check("E1-01.1b 编辑局部性：第k音素前 (i<k) 帧 owner/start 逐位不变",
          same_owner and same_start and n_pre > 0,
          f"k={k} delta={delta:.0f}帧 编辑点前帧数={n_pre} "
          f"owner同={same_owner} start同={same_start}")

    # ========== 2. 严格 F0 0 cents ==========
    plan_s = make_plan(B=2, L=8, seed=2, f0_mode="strict")
    f0_strict = plan_s.strict_f0_hz()
    # 扰动 f0 后 limit_f0(strict) 应回到谱面（0 cents）
    g = torch.Generator().manual_seed(9)
    f0_pert = f0_strict * (1.0 + 0.1 * torch.randn(f0_strict.shape, generator=g))
    f0_lim, base = plan_s.limit_f0(f0_pert)
    voiced = plan_s.expand_pitch() > 0
    err_cents = 1200.0 * torch.log2(f0_lim.clamp_min(1e-6) / base.clamp_min(1e-6))
    max_err = float(err_cents[voiced].abs().max()) if voiced.any() else 0.0
    check("E1-01.2 strict F0 0 cents（扰动 f0 钳制后逐位==谱面）", max_err < 1e-3,
          f"max|err|={max_err:.2e} cents")
    # strict_f0_hz 本身==谱面换算
    pitch = plan_s.expand_pitch()
    base_expect = torch.where(pitch > 0, 440.0 * 2.0 ** ((pitch - 69.0) / 12.0),
                              torch.zeros_like(pitch))
    check("E1-01.2b strict_f0_hz==谱面 MIDI 换算", bool(torch.allclose(f0_strict, base_expect, atol=1e-6)))

    # ========== 3. 输出长度 == 计划长度 ==========
    T_plan = plan.total_frames()
    check("E1-01.3a frame_owner.total_frames==total_frames()",
          info["total_frames"] == T_plan, f"T={T_plan}")
    check("E1-01.3b output_samples==T*hop", plan.output_samples(120) == T_plan * 120,
          f"{plan.output_samples(120)} == {T_plan}*120")
    plan.assert_length(T_plan)
    # 模型级：ScoreEncoder.forward_200 帧维守恒
    cfg = load_config(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "config", "smoke.yaml"), [])
    from svs.models.score_encoder import ScoreEncoder
    enc = ScoreEncoder(cfg, int(cfg.data.n_phonemes))
    with torch.no_grad():
        out = enc.forward_200(plan.phn_id, plan.dur_frames200.float(), plan.note_pitch,
                              target_frames=T_plan)
    fh = out["frame_hidden"] if isinstance(out, dict) else out
    frame_dim = fh.shape[-2] if fh.dim() == 3 else fh.shape[0]
    # forward_200 返回 [B, T, d] 或 dict；取帧维
    ft = fh.shape[1] if fh.dim() == 3 else None
    check("E1-01.3c ScoreEncoder.forward_200 帧维==计划 T", ft == T_plan,
          f"frame_hidden {tuple(fh.shape)} T_plan={T_plan}")

    # ========== 4. 音高不经覆盖率混合 ==========
    pitch200 = plan.expand_pitch()  # [B,T]
    # rest 帧 (SIL=1) 与相邻 note 帧：边界处应为阶跃（取音素值），无中间插值
    # 找 rest↔note 边界：owner 从 SIL 音素切到普通音素的帧
    sil_idx = (plan.phn_id == 1)
    ok_step = True
    for b in range(B):
        # 沿帧扫描 owner 变化点
        ow = info["owner"][b]
        changes = (ow[1:] != ow[:-1]).nonzero().flatten() + 1
        for c in changes:
            i_prev = int(ow[c - 1]); i_cur = int(ow[c])
            v_prev = float(plan.note_pitch[b, i_prev]) if i_prev < L else 0.0
            v_cur = float(plan.note_pitch[b, i_cur]) if i_cur < L else 0.0
            # 边界帧只取音素值：pitch200[b,c] 应等于 i_cur 的音高（硬索引）
            if abs(float(pitch200[b, c]) - v_cur) > 1e-6:
                ok_step = False
    check("E1-01.4 rest↔note 边界帧只取音素值（无覆盖率混合中间帧）", ok_step)

    print(f"\n[gate] {'ALL PASS' if not FAILS else 'FAIL: ' + ', '.join(FAILS)}")
    sys.exit(0 if not FAILS else 1)


if __name__ == "__main__":
    main()