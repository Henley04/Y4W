#!/usr/bin/env python3
"""导出 best.pt 的纯模型 state_dict（去掉 optimizer/EMA），便于小体积回传与推理加载。"""
import os

import torch

SRC = "/work1/share/henley979/svs-data/out/step3_joint_bw/best.pt"
DST = "/public/home/henley/bw_out/best_model_only.pt"

ck = torch.load(SRC, map_location="cpu", weights_only=False)
print("top-level keys:", list(ck.keys()) if isinstance(ck, dict) else type(ck))
print("step:", ck.get("step") if isinstance(ck, dict) else None)

sd = None
for k in ("model", "state_dict", "ema_model"):
    if isinstance(ck, dict) and isinstance(ck.get(k), dict):
        sd = ck[k]
        print("using key:", k)
        break
if sd is None:
    sd = ck
    print("fallback: treat whole payload as state_dict")

n = sum(v.numel() for v in sd.values() if torch.is_tensor(v))
print("param count:", n, "(%.3f M)" % (n / 1e6))
os.makedirs(os.path.dirname(DST), exist_ok=True)
torch.save({"model": sd, "step": ck.get("step") if isinstance(ck, dict) else None}, DST)
print("saved:", DST, os.path.getsize(DST), "bytes")
print("EXPORT_DONE")
