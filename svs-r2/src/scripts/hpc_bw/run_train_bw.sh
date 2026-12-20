#!/bin/bash
# BW-1 单卡 15h 联合微调（04_joint_finetune，AMP bf16）
# 运行环境 = 镜像 rootfs DTK26.04 + 宿主机 /opt/hyhal 运行时（已验证 torch sees "BW"）
exec > /public/home/henley/train_bw.log 2>&1
exec 2>&1
set -x
date

R=/work1/share/henley979/svs-data/bwimg/rootfs
DK=$R/opt/dtk-26.04
LOADER=$R/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2
PY=$R/usr/bin/python3.10
HLP=/opt/hyhal/hsa/lib:/opt/hyhal/lib:/opt/hyhal/lib64:$DK/.hyhal/rocm_smi/lib:$DK/.hyhal/lib:$DK/hip/lib:$DK/llvm/lib:$DK/lib:$DK/lib64:$DK/dushmem/lib:$DK/opencl/lib:$DK/dcc/gcvm/lib
GLP=$HLP:$R/usr/local/lib:$R/usr/lib/x86_64-linux-gnu:$R/lib/x86_64-linux-gnu
unset LD_LIBRARY_PATH HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES

MAN=/work1/share/henley979/svs-data/feat15h/manifest.jsonl
STATS=/work1/share/henley979/svs-data/feat15h/stats.json
OUT=/work1/share/henley979/svs-data/out/step3_joint_bw
SMOKE=/work1/share/henley979/svs-data/out/smoke_bw
mkdir -p /work1/share/henley979/svs-data/out
cd /public/home/henley/nonauto-svs-code
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

run_py() {
  LD_LIBRARY_PATH=$HLP "$LOADER" --library-path "$GLP" "$PY" "$@"
}

echo "=== SMOKE 5 steps (BW, amp bf16) ==="
rm -rf $SMOKE
run_py scripts/04_joint_finetune.py --config 15h --manifest $MAN --stats $STATS \
  --device cuda --out $SMOKE --steps 5 --allow-random-spk \
  --overrides train.amp=true train.amp_dtype=bf16 train.batch_size=16 train.grad_accum=1 data.max_valid_frames=25600 > /public/home/henley/train_smoke.log 2>&1
echo SMOKE_EXIT=$?
tail -30 /public/home/henley/train_smoke.log
if [ ! -f $SMOKE/train_stats.json ]; then echo SMOKE_FAILED; exit 1; fi

echo "=== FULL 30000 steps (BW, amp bf16) ==="
run_py scripts/04_joint_finetune.py --config 15h --manifest $MAN --stats $STATS \
  --device cuda --out $OUT --steps 30000 --allow-random-spk \
  --overrides train.amp=true train.amp_dtype=bf16 train.batch_size=16 train.grad_accum=1 data.max_valid_frames=25600
echo TRAIN_EXIT=$?
ls -la $OUT 2>/dev/null
date
echo TRAIN_SCRIPT_DONE
