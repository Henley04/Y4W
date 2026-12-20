#!/usr/bin/env python3
"""Step 15：声学重建损失数值探针（TRAINING_PRE_TODO E1-07）。

专家意见 E1-07：归一化 mel 重建损失「不可重复减均值」，需核对损失口径。
实现为 `err = (p-μ)/s - (t-μ)/s`；因 pred/target 用**同一** μ，代数上恒等于
`(p-t)/s`（μ 抵消）。本探针用随机 pred/target 做数值验证：

1. 均值抵消恒等式：max|((p-μ)/s - (t-μ)/s) - (p-t)/s| < 1e-6（无重复均值项）。
2. mel 域（bap_dim=0）带统计量：acoustic_reconstruction == 手算 masked |p-t|/s（<1e-6）。
3. bap_dim=0 分支：metrics['bap_l1'] 恒为 0。
4. 缺统计量回退 0/1：loss == 手算 masked |p-t|（等权 dB L1）。
5. 旧 43 维路径（bap_dim>0）：mcep/bap 分组归一化与手算一致。
6. mask 正确性：被 mask 的帧不计入（与手算同 mask 一致）。

用法：python3 scripts/15_loss_numerical_probe.py
退出码：0=全部 PASS，1=存在 FAIL。
"""
from __future__ import annotations

import sys
import os
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from svs.train.losses import acoustic_reconstruction, masked_mean

TOL = 1e-6
FAILS = []


def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    print(f"[{tag}] {name}" + (f" | {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def hand_masked_l1_norm(pred, target, mean, scale, mask):
    """手算：masked mean of |p-t|/scale（mean 抵消，与实现同口径）。"""
    mean = torch.as_tensor(mean, dtype=pred.dtype).view(1, -1, 1)
    scale = torch.as_tensor(scale, dtype=pred.dtype).view(1, -1, 1)
    err = ((pred - target) / scale).abs()
    return masked_mean(err, mask)


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    B, C, T = 2, 80, 16
    pred = torch.randn(B, C, T, dtype=torch.float64) * 10 - 50   # dB 域量级
    target = torch.randn(B, C, T, dtype=torch.float64) * 10 - 50
    vmean = (np.random.randn(C) * 2 - 49.5).tolist()              # 逐维 logmsp_mean
    vscale = (np.abs(np.random.randn(C)) * 5 + 10).tolist()       # 逐维 logmsp_scale
    mask = torch.ones(B, 1, T, dtype=torch.float64)
    mask[:, :, -4:] = 0.0   # 尾部 4 帧为 padding

    # ---- 1. 均值抵消恒等式 ----
    mu = torch.as_tensor(vmean, dtype=torch.float64).view(1, -1, 1)
    s = torch.as_tensor(vscale, dtype=torch.float64).view(1, -1, 1)
    impl = ((pred - mu) / s - (target - mu) / s).abs()
    hand = ((pred - target) / s).abs()
    d_id = float((impl - hand).abs().max())
    check("E1-07.1 均值抵消恒等式 ((p-μ)/s-(t-μ)/s)==(p-t)/s", d_id < TOL,
          f"max|Δ|={d_id:.3e} < {TOL:g}")

    # ---- 2. mel 域带统计量：实现 == 手算 ----
    cfg = SimpleNamespace(
        model=SimpleNamespace(mcep_dim=C, bap_dim=0, feat_dim=C),
        data=SimpleNamespace(vae_mean=vmean, vae_scale=vscale,
                             mcep_mean=0.0, mcep_std=1.0, bap_mean=0.0, bap_std=1.0),
        train=SimpleNamespace(lam_bap=5.0, lam_unc=0.1),
    )
    loss, metrics = acoustic_reconstruction(pred, target, cfg=cfg, mask=mask)
    hand_val = hand_masked_l1_norm(pred, target, vmean, vscale, mask)
    d2 = float(abs(loss.item() - hand_val.item()))
    check("E1-07.2 mel域(bap_dim=0)带统计量 == 手算 masked|p-t|/s", d2 < TOL,
          f"impl={loss.item():.8f} hand={hand_val.item():.8f} |Δ|={d2:.3e}")

    # ---- 3. bap_dim=0 分支 bap_l1 恒 0 ----
    check("E1-07.3 bap_dim=0 分支 bap_l1==0", float(metrics["bap_l1"]) == 0.0,
          f"bap_l1={metrics['bap_l1']}")

    # ---- 4. 缺统计量回退 0/1 ----
    cfg_nostats = SimpleNamespace(
        model=SimpleNamespace(mcep_dim=C, bap_dim=0, feat_dim=C),
        data=SimpleNamespace(vae_mean=None, vae_scale=None,
                             mcep_mean=0.0, mcep_std=1.0, bap_mean=0.0, bap_std=1.0),
        train=SimpleNamespace(lam_bap=5.0, lam_unc=0.1),
    )
    loss4, _ = acoustic_reconstruction(pred, target, cfg=cfg_nostats, mask=mask)
    hand4 = hand_masked_l1_norm(pred, target, [0.0] * C, [1.0] * C, mask)
    d4 = float(abs(loss4.item() - hand4.item()))
    check("E1-07.4 缺统计量回退0/1 == 手算 masked|p-t|", d4 < TOL,
          f"impl={loss4.item():.8f} hand={hand4.item():.8f} |Δ|={d4:.3e}")

    # ---- 5. 旧 43 维路径（bap_dim>0）----
    Cm, Cb = 40, 3
    pred43 = torch.randn(B, Cm + Cb, T, dtype=torch.float64)
    targ43 = torch.randn(B, Cm + Cb, T, dtype=torch.float64)
    m_mean = (np.random.randn(Cm) * 0.1).tolist()
    m_std = (np.abs(np.random.randn(Cm)) * 0.1 + 0.05).tolist()
    b_mean = (np.random.randn(Cb) * 0.05).tolist()
    b_std = (np.abs(np.random.randn(Cb)) * 0.05 + 0.05).tolist()
    cfg43 = SimpleNamespace(
        model=SimpleNamespace(mcep_dim=Cm, bap_dim=Cb, feat_dim=Cm + Cb),
        data=SimpleNamespace(mcep_mean=m_mean, mcep_std=m_std,
                             bap_mean=b_mean, bap_std=b_std,
                             vae_mean=None, vae_scale=None),
        train=SimpleNamespace(lam_bap=5.0, lam_unc=0.1),
    )
    loss5, met5 = acoustic_reconstruction(pred43, targ43, cfg=cfg43, mask=mask)
    # 手算：mcep 分组 + lam_bap * bap 分组
    mm = torch.as_tensor(m_mean, dtype=torch.float64).view(1, -1, 1)
    ms = torch.as_tensor(m_std, dtype=torch.float64).view(1, -1, 1)
    bm = torch.as_tensor(b_mean, dtype=torch.float64).view(1, -1, 1)
    bs = torch.as_tensor(b_std, dtype=torch.float64).view(1, -1, 1)
    p_m, t_m = pred43[:, :Cm], targ43[:, :Cm]
    p_b, t_b = pred43[:, Cm:Cm + Cb], targ43[:, Cm:Cm + Cb]
    err_m = ((p_m - mm) / ms - (t_m - mm) / ms).abs()
    err_b = ((p_b - bm) / bs - (t_b - bm) / bs).abs()
    hand5 = masked_mean(err_m, mask) + 5.0 * masked_mean(err_b, mask)
    d5 = float(abs(loss5.item() - hand5.item()))
    # 旧 43 维路径 bap 尺度小（b_std~0.05），除法放大绝对浮点噪声；用相对误差判定。
    rel5 = d5 / max(abs(hand5.item()), 1e-12)
    check("E1-07.5 旧43维路径(bap_dim>0)分组归一化 == 手算(相对误差)", rel5 < 1e-6,
          f"impl={loss5.item():.8f} hand={hand5.item():.8f} |Δ|={d5:.3e} "
          f"rel={rel5:.3e} bap_l1={met5['bap_l1']:.6f}")

    # ---- 6. mask 正确性：全 1 mask 下 padding 帧不计入 ----
    mask_full = torch.ones(B, 1, T, dtype=torch.float64)
    loss_m, _ = acoustic_reconstruction(pred, target, cfg=cfg, mask=mask)
    loss_f, _ = acoustic_reconstruction(pred, target, cfg=cfg, mask=mask_full)
    # mask 版应只平均前 T-4 帧；手算对照
    hand_m = hand_masked_l1_norm(pred, target, vmean, vscale, mask)
    check("E1-07.6 mask 排除 padding 帧（与手算同 mask 一致）",
          float(abs(loss_m.item() - hand_m.item())) < TOL and
          not torch.allclose(loss_m, loss_f),
          f"masked={loss_m.item():.6f} full={loss_f.item():.6f} (应不等)")

    print(f"\n[probe] {'ALL PASS' if not FAILS else 'FAIL: ' + ', '.join(FAILS)}")
    sys.exit(0 if not FAILS else 1)


if __name__ == "__main__":
    main()