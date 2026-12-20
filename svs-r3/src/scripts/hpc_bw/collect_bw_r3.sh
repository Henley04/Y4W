#!/bin/bash
# 收集 step3_joint_bw_r3 训练产物 → /public/share/henley979/bw_out_r3（云存储/share 根目录）
exec > /public/home/henley/collect_bw_r3.log 2>&1
exec 2>&1
set -x
date

R=/work1/share/henley979/svs-data/bwimg/rootfs
DK=$R/opt/dtk-26.04
LOADER=$R/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2
PY=$R/usr/bin/python3.10
HLP=/opt/hyhal/hsa/lib:/opt/hyhal/lib:/opt/hyhal/lib64:$DK/.hyhal/rocm_smi/lib:$DK/.hyhal/lib:$DK/hip/lib:$DK/llvm/lib:$DK/lib:$DK/lib64:$DK/dushmem/lib:$DK/opencl/lib:$DK/dcc/gcvm/lib
GLP=$HLP:$R/usr/local/lib:$R/usr/lib
export LD_LIBRARY_PATH=$GLP
export MPLCONFIGDIR=/tmp/matplotlib
export PYTHONDONTWRITEBYTECODE=1

OUT=/work1/share/henley979/svs-data/out/step3_joint_bw_r3
DST=/public/share/henley979/bw_out_r3
mkdir -p "$DST"

"$LOADER" --library-path "$GLP" "$PY" - <<'PYEOF'
import os, shutil, hashlib
OUT = "/work1/share/henley979/svs-data/out/step3_joint_bw_r3"
DST = "/public/share/henley979/bw_out_r3"
os.makedirs(DST, exist_ok=True)
files = ["best.pt", "joint.pt", "train_stats.json", "train_history.json",
         "param_audit.json", "ref_fallback_audit.json"]
for f in files:
    src = os.path.join(OUT, f)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(DST, f))
shutil.copy2("/public/home/henley/train_bw_r3.log",
             os.path.join(DST, "train_bw_r3.log"))

print("=== DST 清单（大小 + sha256） ===")
for f in sorted(os.listdir(DST)):
    p = os.path.join(DST, f)
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    print(f, os.path.getsize(p), h.hexdigest())
print("COLLECT_DONE")
PYEOF
echo COLLECT_EXIT=$?
date