#!/bin/bash
# BW-1 单卡 15h 基模完整训练（第二轮，2026-12-20）
# - 代码：/public/home/henley/nonauto-svs-code-r2（由 svs-code-r2.tar.gz 解压）
# - 数据：/work1/share/henley979/svs-data/feat15h
# - 30000 步、关闭早停、四条件验证、课程 500/1000/1500 起步
exec > /public/home/henley/train_bw_r2.log 2>&1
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
OUT=/work1/share/henley979/svs-data/out/step3_joint_bw_r2
SMOKE=/work1/share/henley979/svs-data/out/smoke_bw_r2
CODE=/public/home/henley/nonauto-svs-code-r2

mkdir -p /work1/share/henley979/svs-data/out "$CODE"
tar -xzf /public/home/henley/svs-code-r2.tar.gz -C "$CODE"
ln -sfn /public/home/henley/nonauto-svs-code/pretrained "$CODE/pretrained"
cd "$CODE"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

run_py() {
  LD_LIBRARY_PATH=$HLP "$LOADER" --library-path "$GLP" "$PY" "$@"
}

echo "=== CODE PREFLIGHT ==="
pwd
sha256sum config/15h.yaml svs/train/curriculum.py svs/train/trainer.py scripts/04_joint_finetune.py
grep -nE "max_steps|early_stop_patience|eval_every|gt_f0_start|gt_phn_start|score_only_start|eval_conditions|eval_primary" config/15h.yaml || true
test -f pretrained/vaesifigan/vaesifigan.pkl && echo VAE_OK || { echo VAE_MISSING; exit 1; }
test -f "$MAN" && echo MANIFEST_OK || { echo MANIFEST_MISSING; exit 1; }
test -f "$STATS" && echo STATS_OK || { echo STATS_MISSING; exit 1; }

if [ -f "$OUT/train_stats.json" ]; then
  echo "ALREADY_DONE: $OUT/train_stats.json exists; refusing to overwrite"
  exit 0
fi

echo "=== NODE GPU PREFLIGHT ==="
hostname
ls -l /dev/kfd /dev/dri 2>&1 || true
hy-smi 2>&1 | head -30 || true
LD_LIBRARY_PATH=$HLP "$LOADER" --library-path "$GLP" "$PY" - <<'PY'
import torch
print("torch", torch.__version__)
print("hip", getattr(torch.version, "hip", None))
print("cuda_available", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device0", torch.cuda.get_device_name(0))
    x = torch.zeros(8, device="cuda")
    print("alloc_ok", float(x.sum().item()))
else:
    raise SystemExit(2)
PY
PRE_EXIT=$?
if [ "$PRE_EXIT" -ne 0 ]; then
  echo "NODE_GPU_UNAVAILABLE exit=$PRE_EXIT node=$(hostname)"
  exit "$PRE_EXIT"
fi

echo "=== SMOKE 5 steps (BW, amp bf16) ==="
rm -rf "$SMOKE"
run_py scripts/04_joint_finetune.py --config 15h --manifest "$MAN" --stats "$STATS" \
  --device cuda --out "$SMOKE" --steps 5 --allow-random-spk \
  --overrides train.amp=true train.amp_dtype=bf16 train.batch_size=16 train.grad_accum=1 data.max_valid_frames=25600 > /public/home/henley/train_smoke_r2.log 2>&1
echo SMOKE_EXIT=$?
tail -40 /public/home/henley/train_smoke_r2.log
if [ ! -f "$SMOKE/train_stats.json" ]; then echo SMOKE_FAILED; exit 1; fi

echo "=== FULL 30000 steps (BW, amp bf16, no early stop) ==="
run_py scripts/04_joint_finetune.py --config 15h --manifest "$MAN" --stats "$STATS" \
  --device cuda --out "$OUT" --steps 30000 --allow-random-spk \
  --overrides train.amp=true train.amp_dtype=bf16 train.batch_size=16 train.grad_accum=1 data.max_valid_frames=25600
TRAIN_EXIT=$?
echo TRAIN_EXIT=$TRAIN_EXIT
ls -la "$OUT" 2>/dev/null
date
echo TRAIN_SCRIPT_DONE
exit $TRAIN_EXIT
