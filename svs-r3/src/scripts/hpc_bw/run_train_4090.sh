#!/bin/bash
# 昆山 4090 24GB 单卡基模完整训练（2026-12-20）
# 等效 batch：batch_size=4 × grad_accum=3，max_valid_frames=8000
# 与原 BW 的 16×1 / 25600 帧/update 接近（24k vs 25.6k 帧上限）
exec > /public/home/henley/train_4090.log 2>&1
exec 2>&1
set -x
date
hostname
nvidia-smi || true

CODE=/public/home/henley/nonauto-svs-code-r2
DATA=/public/share/henley979/svs-data/feat15h
MAN=$DATA/manifest.jsonl
STATS=$DATA/stats.json
OUT=/public/share/henley979/svs-data/out/step3_joint_4090
SMOKE=/public/share/henley979/svs-data/out/smoke_4090

mkdir -p "$CODE" /public/share/henley979/svs-data/out
tar -xzf /public/home/henley/svs-code-r2.tar.gz -C "$CODE"
ln -sfn /public/home/henley/nonauto-svs-code/pretrained "$CODE/pretrained"
cd "$CODE"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

run_py() {
  python3 "$@"
}

echo "=== CODE/ENV PREFLIGHT ==="
which python3
python3 - <<'PY'
import sys
print("python", sys.version)
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device0", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
for m in ("numpy","scipy","soundfile","yaml","tqdm","librosa"):
    try:
        mod=__import__(m); print("OK", m, getattr(mod,"__version__",""))
    except Exception as e:
        print("MISSING", m, repr(e))
PY
test -f pretrained/vaesifigan/vaesifigan.pkl && echo VAE_OK || { echo VAE_MISSING; exit 1; }
test -f "$MAN" && echo MANIFEST_OK || { echo MANIFEST_MISSING; exit 1; }
test -f "$STATS" && echo STATS_OK || { echo STATS_MISSING; exit 1; }
sha256sum config/15h.yaml svs/train/curriculum.py svs/train/trainer.py scripts/04_joint_finetune.py

if [ -f "$OUT/train_stats.json" ]; then
  echo "ALREADY_DONE: $OUT/train_stats.json exists; refusing to overwrite"
  exit 0
fi

echo "=== SMOKE 5 steps (4090, amp bf16, 4x8000) ==="
rm -rf "$SMOKE"
run_py scripts/04_joint_finetune.py --config 15h --manifest "$MAN" --stats "$STATS" \
  --device cuda --out "$SMOKE" --steps 5 --allow-random-spk \
  --overrides train.amp=true train.amp_dtype=bf16 train.batch_size=4 train.grad_accum=3 data.max_valid_frames=8000 > /public/home/henley/train_smoke_4090.log 2>&1
echo SMOKE_EXIT=$?
tail -50 /public/home/henley/train_smoke_4090.log
if [ ! -f "$SMOKE/train_stats.json" ]; then echo SMOKE_FAILED; exit 1; fi

echo "=== FULL 30000 steps (4090, amp bf16, no early stop) ==="
run_py scripts/04_joint_finetune.py --config 15h --manifest "$MAN" --stats "$STATS" \
  --device cuda --out "$OUT" --steps 30000 --allow-random-spk \
  --overrides train.amp=true train.amp_dtype=bf16 train.batch_size=4 train.grad_accum=3 data.max_valid_frames=8000
TRAIN_EXIT=$?
echo TRAIN_EXIT=$TRAIN_EXIT
ls -la "$OUT" 2>/dev/null
date
echo TRAIN_SCRIPT_DONE
exit $TRAIN_EXIT
