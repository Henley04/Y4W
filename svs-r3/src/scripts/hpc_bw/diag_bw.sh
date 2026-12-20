#!/bin/bash
exec > /public/home/henley/diag_bw.log 2>&1
exec 2>&1
set -x
date
hostname
id
echo "=== devices ==="
ls -l /dev/kfd /dev/dri 2>&1
ls -l /dev/dri/by-path 2>&1
echo "=== hyhal ==="
ls -ld /opt/hyhal /opt/hyhal/hsa/lib /opt/hyhal/lib 2>&1
echo "=== env ==="
env | sort | grep -Ei 'HIP|CUDA|ROCR|HSA|LD_LIBRARY|PATH=' || true
echo "=== smi ==="
which hy-smi rocminfo 2>&1 || true
hy-smi 2>&1 | head -40 || true
rocminfo 2>&1 | head -80 || true

R=/work1/share/henley979/svs-data/bwimg/rootfs
DK=$R/opt/dtk-26.04
LOADER=$R/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2
PY=$R/usr/bin/python3.10
HLP=/opt/hyhal/hsa/lib:/opt/hyhal/lib:/opt/hyhal/lib64:$DK/.hyhal/rocm_smi/lib:$DK/.hyhal/lib:$DK/hip/lib:$DK/llvm/lib:$DK/lib:$DK/lib64:$DK/dushmem/lib:$DK/opencl/lib:$DK/dcc/gcvm/lib
GLP=$HLP:$R/usr/local/lib:$R/usr/lib/x86_64-linux-gnu:$R/lib/x86_64-linux-gnu
unset LD_LIBRARY_PATH HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES

LD_LIBRARY_PATH=$HLP "$LOADER" --library-path "$GLP" "$PY" - <<'PY'
import os, torch
print("torch", torch.__version__)
print("torch.version.hip", getattr(torch.version, "hip", None))
print("cuda.is_available", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
print("HIP_VISIBLE_DEVICES", os.environ.get("HIP_VISIBLE_DEVICES"))
print("ROCR_VISIBLE_DEVICES", os.environ.get("ROCR_VISIBLE_DEVICES"))
if torch.cuda.is_available():
    print("device0", torch.cuda.get_device_name(0))
    x = torch.zeros(8, device="cuda")
    print("alloc ok", x.sum().item())
PY
echo DIAG_EXIT=$?
date
echo DIAG_DONE
