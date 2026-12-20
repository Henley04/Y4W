#!/bin/bash
# BW-1 单卡 15h 全量训练 r3（warp 对齐修复版，2026-12-20）
# - 代码：/public/home/henley/nonauto-svs-code-r3（svs-code-r3.tar.gz 解压，commit 6ef46a8）
# - 数据：/work1/share/henley979/svs-data/feat15h
# - 30000 步、关闭早停、四条件验证、课程 1000/3000（与 r2 相同）、warp 对齐开启
# - 按用户指示跳过 smoke，直接全量
exec > /public/home/henley/train_bw_r3.log 2>&1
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
export HSA_ENABLE_SDMA=0 HSA_DISABLE_ALTPACK=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export MPLCONFIGDIR=/tmp/matplotlib
export PYTHONDONTWRITEBYTECODE=1
CODE=/public/home/henley/nonauto-svs-code-r3
DATA=/work1/share/henley979/svs-data
MAN=$DATA/feat15h/manifest.jsonl
STATS=$DATA/feat15h/stats.json
OUT=$DATA/out/step3_joint_bw_r3

run_py() {
  "$LOADER" --library-path "$GLP" "$PY" "$@"
}

cd "$CODE"
echo "=== BW r3 (warp alignment) 全量训练，无 smoke ==="
git -C "$CODE" log --oneline -1 2>/dev/null || echo "(tar 解压，无 git 元数据；预期 commit 6ef46a8)"
run_py -c "import torch; print('torch', torch.__version__, 'cuda avail:', torch.cuda.is_available())"

# warp 开关自检：04 必须含 pred_dur_alignment 接线（无 smoke 的唯一防线）
grep -n "pred_dur_alignment" scripts/04_joint_finetune.py | head -5
grep -n "warp_index_pred_to_gt" svs/models/timing.py | head -3
echo "=== FULL 30000 steps (BW, amp bf16, warp align, no early stop) ==="
run_py scripts/04_joint_finetune.py --config 15h --manifest "$MAN" --stats "$STATS" \
  --device cuda --out "$OUT" --steps 30000 --allow-random-spk \
  --overrides train.amp=true train.amp_dtype=bf16 train.batch_size=16 train.grad_accum=1 data.max_valid_frames=25600 train.pred_dur_alignment=warp
TRAIN_EXIT=$?
echo TRAIN_EXIT=$TRAIN_EXIT
ls -la "$OUT" 2>/dev/null
date
echo TRAIN_SCRIPT_DONE
exit $TRAIN_EXIT