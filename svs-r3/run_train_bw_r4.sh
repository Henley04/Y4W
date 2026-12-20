#!/bin/bash
# r4：修复「DCU 镜像无 torchaudio」后（svs/speaker/fbank.py 纯 torch Kaldi FBank80 等价实现）的全量 BW 训练
# - 数据：/work1/share/henley979/svs-data/feat15h
# - 30000 步、关闭早停、四条件验证、课程 1000/3000（与 r2 相同）、warp 对齐开启
# - 先全量构建 speaker cache（ERes2NetV2），再训练；不做 smoke（另由 r4 smoke 作业验证）
exec > /public/home/henley/train_bw_r4.log 2>&1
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
OUT=/work1/share/henley979/svs-data/out/step3_joint_bw_r4
CODE=/public/home/henley/nonauto-svs-code-r4

mkdir -p /work1/share/henley979/svs-data/out "$CODE"
tar -xzf /public/home/henley/svs-code-r4.tar.gz -C "$CODE"
rm -f "$CODE/pretrained"; ln -sfn /public/home/henley/pretrained "$CODE/pretrained"
cd "$CODE"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

run_py() {
  LD_LIBRARY_PATH=$HLP "$LOADER" --library-path "$GLP" "$PY" "$@"
}

echo "=== CODE PREFLIGHT ==="
pwd
grep -n "_HAS_TORCHAUDIO\|kaldi_fbank" svs/speaker/backend.py | head -5
ckpt_sha=$(sha256sum pretrained/speaker/eres2netv2/pretrained_eres2netv2.ckpt | awk '{print $1}')
echo "CKPT_SHA=$ckpt_sha"
if [ "$ckpt_sha" != "0eb4057106b2573dd7b132cf0c36273ab29afd192c1610f80baa9c556dbb963c" ]; then
  echo "CKPT_SHA_MISMATCH"; exit 1
fi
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
LD_LIBRARY_PATH=$HLP "$LOADER" --library-path "$GLP" "$PY" - <<'PY'
import torch
print("torch", torch.__version__)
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

echo "=== BUILD SPEAKER CACHE (full) ==="
if [ ! -f "$CODE/outputs/speaker_cache/eres2netv2/metadata.json" ]; then
  mkdir -p "$CODE/outputs/speaker_cache"
  # 数据里存在 <1.0s 的极短参考片段（如 0.96s），按 min_input_sec 契约跳过并计数，
  # 由训练启动时的跨曲参考池审计（forbid_ref_fallback=true）兜底校验覆盖率。
  run_py scripts/24_extract_speaker_cache.py --backend eres2netv2 \
    --manifest "$MAN" --config 15h --device cuda --allow-skip-invalid \
    --output "$CODE/outputs/speaker_cache/eres2netv2" || { echo CACHE_BUILD_FAILED; exit 1; }
else
  echo "CACHE_EXISTS"
fi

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
