"""批4b：200Hz 高分辨率时序展开与边界标签。

核心能力：
- phn_dur 以 200Hz 帧（5ms）表达时，音素边界可落在任意 5ms 格点，
  −30ms = −6 帧，不再被 50Hz（20ms）的 round 抹掉。
- 覆盖率加权展开：主干直接在 200Hz 运行（`forward_200.low_blocks`，用户拍板），
  按音素的 200Hz 时长 repeat；对不满整帧的音素尾部，用相邻音素内容的覆盖率
  加权混合，使边界移动在 200Hz 声学特征上连续、可测（旧「50Hz 主干上采样」
  是 legacy 路径，非主链）。
- boundary_target_200：在 200Hz 直接构造边界标签（radius 单位=5ms 帧）。

设计原则：这些是纯函数，无状态，可被 score_encoder / 损失 / 门直接调用；
50Hz 旧路径保持不动（批4a 的 _expand 兼容），由 cfg 开关切换。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from svs.data.phone_vocab import ART_NUM_CLASSES, ART_FEATURE_DIM, build_articulation_lut_tensor

# 帧条件前 17 维为位置/事件/时间基标量；其后接 ART_NUM_CLASSES 维 one-hot 发音类别。
FRAME_TIMING_BASE_DIM = 17
FRAME_TIMING_FEATURE_DIM = FRAME_TIMING_BASE_DIM + ART_FEATURE_DIM
# 显式事件特征列（供 Mel Refiner event_gate 使用，F0-free）：is_start/is_end/is_short/min_dist
EVENT_FEATURE_INDICES = (4, 5, 6, 8)
EVENT_FEATURE_DIM = len(EVENT_FEATURE_INDICES)


def expand_200hz(h50, dur_frames200, target_frames=None, valid_mask=None,
                 coverage_blend=True):
    """把 50Hz 内容主干 h 展开到 200Hz 帧级条件，按 200Hz 音素时长对齐。

    h50: [B, L, C] 50Hz 音素级隐藏（每个音素一个向量）。
    dur_frames200: [B, L] 每个音素的 200Hz 帧数（5ms/帧，可为小数）。
    valid_mask: [B, L] 有效音素（padding 置 0 时长）。
    返回: [B, T, C]，T=target_frames 或总时长；边界按覆盖率加权派生。

    审查 P1-4：coverage_blend=True（训练热路径）改为全向量化实现，无 Python 双
    循环、无 ``.item()`` 同步点。CPU 11.7ms→0.48ms/次，GPU 上消除约 1885 次
    逐步同步。

    **口径修正（第六轮 P3）**：旧注释声称的「与旧实现逐位等价（100 组 max_err=0）」
    已过时——第四轮 P3-1 与子代理追修分别修正了覆盖率混合的 off-by-one（d=27.1
    时 frame27 从 10 修正为 9.1）与「多边界同帧」精确覆盖率，当前实现与旧逐音素
    实现**有意不等价**（旧实现在这些场景是错的）。正确性由 smoke 的独立参考实现
    数值门守护，不再宣称旧实现等价性。coverage_blend=False 是独立消融路径，
    保留旧逐音素 floor 循环（语义不同，不在热路径上）。
    """
    B, L, C = h50.shape
    d = dur_frames200.float()
    if valid_mask is not None:
        d = torch.where(valid_mask, d.clamp_min(0.0), torch.zeros_like(d))
    else:
        d = d.clamp_min(0.0)
    cum = d.cumsum(dim=1)
    prev = torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], dim=1)

    if not coverage_blend:
        # 消融对照：逐音素 floor，保留旧语义（本身不膨胀；不在训练热路径）
        seqs = []
        for i in range(B):
            parts = []
            for j in range(L):
                n = int(d[i, j].long().item())
                if n > 0:
                    parts.append(h50[i, j:j + 1].expand(n, C))
            seqs.append(torch.cat(parts, dim=0) if parts else h50[i, :1].new_zeros(0, C))
        total = target_frames if target_frames is not None else max(s.shape[0] for s in seqs)
        out = torch.zeros(B, total, C, device=h50.device, dtype=h50.dtype)
        for i, s in enumerate(seqs):
            n = min(s.shape[0], total)
            if n > 0:
                out[i, :n] = s[:n]
        return out

    # 审查 P1-4：累积取整分配，总帧数 = round(Σd)，小数按累积误差补偿。
    # 尾帧覆盖率混合「替换」当前音素最后一帧，不追加新帧（与旧实现逐位等价）。
    n = (cum.round() - prev.round()).long()          # [B,L] 每音素帧数 >=0
    n_flat = n.reshape(-1)                            # [B*L]
    src = torch.arange(B * L, device=h50.device).repeat_interleave(n_flat)
    if src.numel() == 0:
        total = target_frames if target_frames is not None else 0
        return torch.zeros(B, total, C, device=h50.device, dtype=h50.dtype)
    starts = torch.cat([torch.zeros(1, device=h50.device, dtype=torch.long),
                        n_flat.cumsum(0)[:-1]])
    # 审查 P3-1：先用整帧分配纯 h_i（不做末帧混合），再把覆盖率混合写到
    # 「边界真正跨越的帧」= floor(cum_i)。旧实现把混合放在当前音素段末帧，
    # frac<0.5（如 d=27.1）时该帧完全属于当前音素，却混成 0.1·自身+0.9·下一，
    # 而真正部分覆盖的 floor(cum_i) 帧却拿纯下一音素 → 内容边界提前 1 帧。
    # 正确语义：帧 floor(cum_i) 覆盖 [floor, floor+1)，左音素占 frac=cum-floor，
    # 右音素占 1-frac；无论 frac 大小，混合帧都是 floor(cum_i)。
    h_flat = h50.reshape(B * L, C)
    bi, pi = src // L, src % L
    val = h_flat[src]
    n_per_batch = n.sum(1)
    batch_off = torch.cat([torch.zeros(1, device=h50.device, dtype=torch.long),
                           n_per_batch.cumsum(0)[:-1]])
    pos_in_batch = torch.arange(src.numel(), device=h50.device) - batch_off[bi]
    total = int(n_per_batch.max().item()) if target_frames is None else target_frames
    out = torch.zeros(B, total, C, device=h50.device, dtype=h50.dtype)
    keep = pos_in_batch < total
    out[bi[keep], pos_in_batch[keep]] = val[keep]

    # 边界覆盖率混合：对每个音素边界 i（0..L-2），在帧 floor(cum_i) 写入
    # h_i*frac + h_{i+1}*(1-frac)。排除 padding 边界（cum 不再增长）与越界。
    if L > 1 and total > 0:
        bounds = cum[:, :-1]                              # [B, L-1]
        bf = bounds.floor().long()                        # 边界帧（floor）
        fr = bounds - bounds.floor()                      # [B, L-1] 左音素占比
        end = cum[:, -1:]                                 # [B,1] 句末（200Hz 帧）
        valid_b = (bf >= 0) & (bf < total) & (fr > 1e-4) & (bounds < end - 1e-4)
        if bool(valid_b.any()):
            bidx = torch.arange(B, device=h50.device)[:, None].expand(B, L - 1)
            mix = h50[:, :-1] * fr[..., None] + h50[:, 1:] * (1.0 - fr[..., None])
            vb, vf = bidx[valid_b], bf[valid_b]
            out[vb, vf] = mix[valid_b]
            # 审查追修（子代理）：相邻亚帧音素（<5ms）的多个边界 floor 到同一帧时，
            # 上面按边界顺序写入会让最后一个边界覆盖先写的 → 该帧只反映首/末音素
            # 的混合，丢失中间音素（如 d=[0.4,0.4,30] 得 120，真覆盖率 80）。
            # 仅对这些「多边界同帧」的稀有帧用精确覆盖率重算：帧 [f,f+1) 内按所有
            # 音素区间 [cum_j, cum_{j+1}) 的 overlap 加权。普通帧（每帧≤1边界）不受影响。
            dup_mask = valid_b.clone()
            # 用 (b*total+f) 作为键统计每帧边界数
            keys = (vb.long() * total + vf).reshape(-1)
            if keys.numel() > 1:
                uniq, inv, counts = torch.unique(keys, return_inverse=True, return_counts=True)
                dup_keys = uniq[counts > 1]
                for dk in dup_keys.tolist():
                    bb = int(dk) // total
                    ff = int(dk) % total
                    fpos = torch.tensor(ff, device=h50.device, dtype=cum.dtype)
                    # 精确覆盖率：音素 j 区间 [cum_{j-1}, cum_j)（cum 前置 0），
                    # 对 [ff, ff+1) 的 overlap 加权求和。
                    zero = torch.zeros(1, 1, device=cum.device, dtype=cum.dtype)
                    edges = torch.cat([zero, cum[bb:bb + 1, :]], dim=1)  # [1, L+1]
                    starts, stops = edges[:, :-1], edges[:, 1:]
                    ov = (torch.minimum(stops, fpos + 1.0) -
                          torch.maximum(starts, fpos)).clamp(0.0, 1.0)  # [1, L]
                    out[bb, ff] = (h50[bb] * ov[0, :, None]).sum(dim=0)
    return out


def boundary_target_200(phn_dur_frames200, total_frames, radius=4, valid_mask=None):
    """在 200Hz 直接构造边界标签 [B, T]。radius 单位=200Hz 帧（5ms）。

    默认 radius=4 = ±4 帧 = ±20ms，与 config.boundary_radius=1（50Hz 帧）
    ×ds_factor=4 的口径一致；01_extract_features 用同一换算构造 npz 标签。
    调用方若传 config 值，须先 ×ds_factor（见 ScoreEncoder.forward_200）。

    phn_dur_frames200: [B, L] 200Hz 帧数。边界位置 = 累积帧数（取整）。
    valid_mask: [B, L] bool，可选。True=有效音素，False=padding/零时长占位。
      第七轮审查 Q2（P0）：只保留两侧都有效、且中心落在 total_frames 内的边界，
      排除右补零造成的句末伪正标签（旧实现把 padding 的平坦 cum 当真实边界）。
      不传时退化为旧行为（全音素有效），兼容独立调用/旧测试。
    """
    # 审查 P1-4：差分数组向量化，无 Python 双循环 / .item()。
    # 关键：相邻音素边界可能 round 到同一帧 → lo/hi 索引重复，必须用
    # index_put_(accumulate=True) 累加；普通 `diff[bi,idx]+=1` 对重复索引只写最后一个。
    B, L = phn_dur_frames200.shape
    dev = phn_dur_frames200.device
    if L == 0:
        return torch.zeros(B, int(total_frames), device=dev)
    cum = phn_dur_frames200.float().cumsum(dim=1)
    centers = cum[:, :-1].round().long()            # [B, L-1]
    # Q2：边界 j 在音素 j 与 j+1 之间；两侧都有效才保留。另排除中心 >= total_frames
    # （累积帧落在句末/之外），与 expand_200hz 的 `bounds < end` 口径一致。
    if valid_mask is None:
        edge_valid = torch.ones(B, max(L - 1, 0), dtype=torch.bool, device=dev)
    else:
        vm = valid_mask.to(torch.bool)
        edge_valid = vm[:, :-1] & vm[:, 1:]
    if L > 1:
        edge_valid = edge_valid & (centers < total_frames)
    lo = (centers - radius).clamp(min=0)
    hi = (centers + radius + 1).clamp(max=total_frames)
    diff = torch.zeros(B, total_frames + 1, device=dev)
    bidx = torch.arange(B, device=dev).repeat_interleave(L - 1)
    lo_idx = lo.reshape(-1).clamp(max=total_frames)
    hi_idx = hi.reshape(-1).clamp(max=total_frames)
    ones = torch.ones_like(lo_idx, dtype=diff.dtype)
    ev = edge_valid.reshape(-1)
    # 无效边界置为中心 0 且权重 0（+1/-1 抵消），保持索引形状不变。
    w = ones * ev.to(diff.dtype)
    diff.index_put_((bidx, lo_idx), w, accumulate=True)
    diff.index_put_((bidx, hi_idx), -w, accumulate=True)
    return diff[:, :total_frames].cumsum(1).clamp(0.0, 1.0)


def warp_index_pred_to_gt(dur_pred, dur_gt, target_frames=None, valid_mask=None):
    """预测栅格 → GT 栅格的逐帧 gather 索引（r3 双展开修复：目标对齐）。

    背景（outputs/ablation_r3/REPORT.md §6）：预测时长批次用 dur_pred 展开帧栅格，
    但 mel/F0/voicing/boundary 目标全部留在 GT 真值时长栅格——尖锐信号（boundary
    ±4 帧尖峰、voicing 阶跃）被逐帧错位监督。r3 受控消融证明这是 r2 边界爆炸的
    唯一根因（B−A 增量：boundary 占 83.9%、voicing 占 14.1%，合计 98%）。
    本函数提供「栅格变换」映射：把 GT 目标按音素内比例重采样到预测栅格，
    使监督与帧栅格严格同栅格。

    映射规则（与 frame_owner_200 / expand_200hz 的累积取整口径一致）：
      对预测栅格帧 t，设其归属音素 i（frame_owner_200 于预测栅格），
      音素内位置 k = t - start_pred[i]，跨度 span_p = end_pred[i] - start_pred[i]；
      取音素内比例位置 k/span_p，GT 源帧为
        g = start_gt[i] + (k * span_gt[i]) // span_p   （整数算术，无浮点误差）
      必落在 [start_gt[i], end_gt[i]-1]。
    恒等性：dur_pred == dur_gt 时，有效帧上 idx 恒等于 arange(T)
    （两栅格累积取整口径一致），由 smoke 数值门守护。

    无效帧（超出预测栅格总时长、或归属无效/padding 音素）idx=0、valid=False，
    调用方必须把它们掩出损失，不得用 clamp 内容参与监督。

    参数：
      dur_pred/dur_gt: [B,L] 200Hz 帧数（float，可小数）；valid_mask [B,L] bool
        可选（True=有效音素，与 expand_200hz/forward_200 同口径）。
    返回：
      (idx [B,T] long, valid [B,T] bool)，T = target_frames 或预测栅格最大总帧数。
    """
    B, L = dur_pred.shape
    dev = dur_pred.device
    vb = valid_mask.to(torch.bool) if valid_mask is not None else None
    dp = dur_pred.float()
    dg = dur_gt.float()
    if vb is not None:
        dp = torch.where(vb, dp.clamp_min(0.0), torch.zeros_like(dp))
        dg = torch.where(vb, dg.clamp_min(0.0), torch.zeros_like(dg))
    else:
        dp = dp.clamp_min(0.0)
        dg = dg.clamp_min(0.0)
    info = frame_owner_200(dp, target_frames=target_frames, valid_mask=vb)
    T = info["total_frames"]
    if L == 0:
        return (torch.zeros(B, T, dtype=torch.long, device=dev),
                torch.zeros(B, T, dtype=torch.bool, device=dev))
    owner = info["owner"]                        # [B,T] 预测栅格音素归属
    start_p = info["start"]                      # [B,T] long
    end_p = info["end"]
    span_p = (end_p - start_p).clamp_min(1)      # [B,T] long >=1
    # GT 栅格音素区间（与预测栅格同累积取整口径）
    edges_g = dg.cumsum(dim=1).round().long()    # [B,L] 音素 i 结束帧
    start_g_ph = torch.cat([torch.zeros(B, 1, dtype=torch.long, device=dev),
                            edges_g[:, :-1]], dim=1)               # [B,L] 起始帧
    sg = start_g_ph.gather(1, owner)             # [B,T]
    eg = edges_g.gather(1, owner)
    span_g = (eg - sg).clamp_min(1)              # [B,T] long
    tl = torch.arange(T, device=dev, dtype=torch.long)[None, :].expand(B, T)
    k = (tl - start_p).clamp_min(0)              # 音素内位置
    idx = sg + (k * span_g) // span_p            # 整数比例映射，精确无浮点误差
    idx = torch.minimum(idx, (eg - 1).clamp_min(0))
    valid = info["frame_valid"]
    idx = torch.where(valid, idx, torch.zeros_like(idx))
    return idx, valid


def frames_to_200(phn_dur_frames50):
    """把 50Hz 帧时长转 200Hz 帧时长（×4），精度仍受 20ms 量化限制；
    仅用于旧 50Hz 数据迁移，新数据应直接以 ms 落盘再按 200Hz 读。"""
    return phn_dur_frames50.float() * 4.0


def frame_owner_200(dur_frames200, target_frames=None, valid_mask=None):
    """200Hz 硬时间索引：返回每帧归属音素下标与有效帧掩码。

    与 expand_200hz 的累积取整分配一致：音素 i 拥有帧区间
    [round(cum_{i-1}), round(cum_i))。用于音高/硬音素身份/位置特征，
    不经过覆盖率混合（专家建议 2026-12-16：禁止 rest→note 产生错误中间音）。
    """
    B, L = dur_frames200.shape
    dev = dur_frames200.device
    if L == 0:
        # 审查 P2：空音素序列（裁剪/异常样本）不得在 edges[:, -1]/gather 越界。
        T = 0 if target_frames is None else int(target_frames)
        z = torch.zeros(B, T, device=dev, dtype=torch.long)
        return {"owner": z, "start": z, "end": z,
                "frame_valid": torch.zeros(B, T, device=dev, dtype=torch.bool),
                "total_frames": T}
    d = dur_frames200.float()
    if valid_mask is not None:
        d = torch.where(valid_mask.to(torch.bool), d.clamp_min(0.0), torch.zeros_like(d))
    else:
        d = d.clamp_min(0.0)
    cum = d.cumsum(dim=1)
    edges = cum.round().long()                                   # [B,L]
    total = int(edges[:, -1].max().item()) if target_frames is None else int(target_frames)
    t = torch.arange(total, device=dev, dtype=torch.long)[None, :].expand(B, total)
    # owner = 已结束音素数 = edges <= t 的计数（零时长音素自动跳过）
    owner = (edges[:, :, None] <= t[:, None, :]).sum(dim=1).long()   # [B,T]
    total_valid = edges[:, -1:].clamp_min(0)                         # [B,1]
    frame_valid = (t < total_valid) & (owner < L)
    owner = owner.clamp(max=max(L - 1, 0))
    # 若 owner 指向零时长/无效音素，帧无效
    if valid_mask is not None:
        vm = valid_mask.to(torch.bool)
        own_valid = vm.gather(1, owner.clamp(max=L - 1)) if L > 0 else torch.zeros_like(frame_valid)
        frame_valid = frame_valid & own_valid
    edges_prev = torch.cat([torch.zeros_like(edges[:, :1]), edges[:, :-1]], dim=1)
    start = edges_prev.gather(1, owner)                              # [B,T]
    end = edges.gather(1, owner)                                     # [B,T]
    owner = torch.where(frame_valid, owner, torch.zeros_like(owner))
    start = torch.where(frame_valid, start, torch.zeros_like(start))
    end = torch.where(frame_valid, end, torch.zeros_like(end))
    return {
        "owner": owner, "start": start, "end": end,
        "frame_valid": frame_valid, "total_frames": total,
    }


def expand_hard_200hz(h50, dur_frames200, target_frames=None, valid_mask=None):
    """按硬时间索引把音素级数值（如 MIDI 音高）展开到 200Hz，不做任何覆盖率混合。"""
    B, L, C = h50.shape
    info = frame_owner_200(dur_frames200, target_frames=target_frames, valid_mask=valid_mask)
    T = info["total_frames"]
    if L == 0:
        return h50.new_zeros(B, T, C)
    owner = info["owner"]
    out = h50.gather(1, owner.unsqueeze(-1).expand(B, T, C))
    out = out * info["frame_valid"].to(out.dtype).unsqueeze(-1)
    return out


def frame_timing_features(phn_id, dur_frames200, target_frames=None, valid_mask=None,
                          frame_ms=5.0):
    """构造逐帧硬身份/位置/事件/时间基特征（专家建议 2026-12-16；第五轮补发音类别）。

    返回 dict:
      owner_ids/prev_ids/next_ids [B,T] long（无效帧为 0=PAD）
      feats [B,T,FRAME_TIMING_FEATURE_DIM=24] float：前 17 维为相对位置、elapsed/remaining(0.1s)、
        覆盖率、起止事件、短音素(<25ms)、log 时长、最近边界距离、elapsed/remaining 指数
        时间基(5/15/40/100ms)；其后 7 维为发音类别 one-hot（审查整改：不再用标量类别，
        避免伪序关系；LUT 由 phone_map_ja.json 符号自动生成）。
      articulation_ids [B,T] long：类别编号（0=PAD..6=UNKNOWN）
      frame_valid [B,T] bool
    """
    B, L = dur_frames200.shape
    dev = dur_frames200.device
    info = frame_owner_200(dur_frames200, target_frames=target_frames, valid_mask=valid_mask)
    T = info["total_frames"]
    if L == 0:
        zl = torch.zeros(B, T, device=dev, dtype=torch.long)
        return {"owner_ids": zl, "prev_ids": zl, "next_ids": zl,
                "feats": torch.zeros(B, T, FRAME_TIMING_FEATURE_DIM, device=dev, dtype=torch.float32),
                "articulation_ids": zl,
                "frame_valid": info["frame_valid"],
                "start": zl, "end": zl, "total_frames": T}
    owner = info["owner"]
    valid = info["frame_valid"]
    t = torch.arange(T, device=dev, dtype=torch.float32)[None, :].expand(B, T)
    start = info["start"].float()
    end = info["end"].float()
    span = (end - start).clamp_min(1.0)
    center = t + 0.5
    rel = ((center - start) / span).clamp(0.0, 1.0)
    elapsed_ms = ((center - start) * frame_ms).clamp_min(0.0)
    remaining_ms = ((end - center) * frame_ms).clamp_min(0.0)
    cover = (torch.minimum(t + 1.0, end) - torch.maximum(t, start)).clamp(0.0, 1.0)
    is_start = (t == start).float()
    is_end = (t == (end - 1.0)).float()
    is_short = (span < 5.0).float()                     # <25 ms 短音素
    log_dur = torch.log1p(span)
    min_dist = torch.minimum(elapsed_ms, remaining_ms)
    tau = [5.0, 15.0, 40.0, 100.0]
    e_basis = [torch.exp(-elapsed_ms / x) for x in tau]
    r_basis = [torch.exp(-remaining_ms / x) for x in tau]
    # 第五轮 3.1：发音类别 one-hot（类别编号由 phone_map_ja.json 符号生成，不手写 ID）。
    # LUT 按设备+词表 mtime/size 缓存（不重建列表/张量，也不做 phn_id.max().item() 同步）；
    # 末位哨兵为 ART_UNKNOWN，越界 ID 一律 clamp 到哨兵。
    lut = build_articulation_lut_tensor(dev)
    feats = torch.stack([
        rel, elapsed_ms / 100.0, remaining_ms / 100.0, cover,
        is_start, is_end, is_short, log_dur / 5.0, min_dist / 100.0,
        *e_basis, *r_basis,
    ], dim=-1)                                            # [B,T,17]
    feats = feats * valid.to(feats.dtype).unsqueeze(-1)

    # 音素 ID 的硬身份与前后文（padding/无效帧归 0）
    ids = torch.where(valid, owner, torch.zeros_like(owner))
    cur_ids = phn_id.gather(1, ids)
    # articulation_class：用当前帧归属的【音素 ID】(cur_ids) 查表，不是音素位置 ids。
    cur_ids = torch.where(valid, cur_ids, torch.zeros_like(cur_ids))
    art_ids = lut[cur_ids.long().clamp(0, lut.numel() - 1)]             # [B,T]
    art_oh = F.one_hot(art_ids, num_classes=ART_NUM_CLASSES).to(torch.float32)  # [B,T,C]
    art_oh = art_oh * valid.to(art_oh.dtype).unsqueeze(-1)
    feats = torch.cat([feats, art_oh], dim=-1)              # [B,T,17+ART_NUM_CLASSES]
    has_prev = valid & (owner > 0)
    prev_idx = (owner - 1).clamp_min(0)
    prev_ids = torch.where(has_prev, phn_id.gather(1, prev_idx), torch.zeros_like(cur_ids))
    has_next = valid & (owner < L - 1)
    next_idx = (owner + 1).clamp(max=max(L - 1, 0))
    next_ids = phn_id.gather(1, next_idx)
    if valid_mask is not None:
        vm = valid_mask.to(torch.bool)
        next_ok = vm.gather(1, next_idx)
        prev_ok = vm.gather(1, prev_idx)
        z = torch.zeros_like(prev_ids)
        prev_ids = torch.where(has_prev & prev_ok, prev_ids, z)
        next_ids = torch.where(has_next & next_ok, next_ids, z)
    else:
        prev_ids = torch.where(has_prev, prev_ids, torch.zeros_like(cur_ids))
        next_ids = torch.where(has_next, next_ids, torch.zeros_like(cur_ids))
    return {
        "owner_ids": cur_ids, "prev_ids": prev_ids, "next_ids": next_ids,
        "feats": feats, "articulation_ids": art_ids, "frame_valid": valid,
        "start": start, "end": end, "total_frames": T,
    }


def extract_event_features(feats):
    """从 frame_timing_features["feats"] 提取显式事件列 [B,T,EVENT_FEATURE_DIM]（F0-free）。"""
    if feats is None:
        return None
    return feats[..., list(EVENT_FEATURE_INDICES)]
