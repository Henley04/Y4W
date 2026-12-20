#!/bin/bash
# BW 验证 v5：镜像 DTK26.04 用户态 + 宿主机 hyhal 运行时（挂载语义复现）
exec > /public/home/henley/bw_v5.log 2>&1
exec 2>&1
set -x
date
R=/work1/share/henley979/svs-data/bwimg/rootfs
DK=$R/opt/dtk-26.04
LOADER=$R/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2
PY=$R/usr/bin/python3.10
LOG=/public/home/henley/bw_v5
mkdir -p $LOG
unset LD_LIBRARY_PATH HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES

# 宿主 hyhal 运行时（驱动匹配）+ 镜像 dtk26.04 用户态
HLP=/opt/hyhal/hsa/lib:/opt/hyhal/lib:/opt/hyhal/lib64:$DK/.hyhal/rocm_smi/lib:$DK/.hyhal/lib:$DK/hip/lib:$DK/llvm/lib:$DK/lib:$DK/lib64:$DK/dushmem/lib:$DK/opencl/lib:$DK/dcc/gcvm/lib
GLP=$HLP:$R/usr/local/lib:$R/usr/lib/x86_64-linux-gnu:$R/lib/x86_64-linux-gnu

echo "=== 0. host hyhal sanity: hy-smi ==="
LD_LIBRARY_PATH=$HLP HYHAL_PATH=/opt/hyhal /opt/hyhal/bin/hy-smi > $LOG/smi.txt 2>&1 || true
grep -E "HCU|GPU|Card|Normal|Error" $LOG/smi.txt | head -6 || true

echo "=== 1. image rocminfo (26.04) + host hyhal ==="
LD_LIBRARY_PATH=$HLP HYHAL_PATH=/opt/hyhal DTKROOT=$DK ROCM_PATH=$DK "$DK/bin/rocminfo" > $LOG/agents.txt 2>&1 || true
grep -cE "^Agent" $LOG/agents.txt || true
grep -E "Marketing Name" $LOG/agents.txt | sort -u | head -8 || true

echo "=== 2. torch device test ==="
LD_LIBRARY_PATH=$HLP "$LOADER" --library-path "$GLP" "$PY" -c 'import torch;print("torch",torch.__version__,"hip",torch.version.hip);print("avail",torch.cuda.is_available(),"n",torch.cuda.device_count());print("name",torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no-dcu");print("archs",torch.cuda.get_arch_list())' > $LOG/torch1.txt 2>&1 || true
tail -8 $LOG/torch1.txt || true

echo "=== 3. bf16+fp32 matmul ==="
LD_LIBRARY_PATH=$HLP "$LOADER" --library-path "$GLP" "$PY" -c 'import torch, time
print("dev", torch.cuda.get_device_name(0))
for dt in (torch.bfloat16, torch.float32):
    a = torch.randn(4096, 4096, device="cuda", dtype=dt); b = torch.randn(4096, 4096, device="cuda", dtype=dt)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(20): c = (a @ b)
    torch.cuda.synchronize(); dt_s = (time.time()-t0)/20
    print(dt, round(2*4096**3/dt_s/1e12, 1), "TFLOPS")
x = torch.randn(256, 128, device="cuda", requires_grad=True); w = torch.randn(128, 128, device="cuda", requires_grad=True)
y = (x @ w).sum(); y.backward()
print("autograd ok", float(x.grad.abs().sum()) > 0)' > $LOG/matmul.txt 2>&1 || true
tail -6 $LOG/matmul.txt || true
echo BW_V5_DONE
date
