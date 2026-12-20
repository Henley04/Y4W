#!/usr/bin/env bash
# 用 ModelScope 真实日语歌声验证 A 路线管线（复现 VALIDATION_REPORT.md）。
# 前置：pip install pyworld soundfile；数据从 modelscope 下载（见报告 §一）。
# 用法：bash scripts/verify_modelscope.sh [数据目录，默认 /tmp/ja_sing/verify]
set -euo pipefail
VERIFY=${1:-/tmp/ja_sing/verify}
cd "$(dirname "$0")/.."
FEAT="$VERIFY/feat/manifest.jsonl"
STATS="$VERIFY/feat/stats.json"
ALIGN="python3.11 scripts/real_data_adapters.py align --wav {wav} --out {out} --label-dir $VERIFY/label --phone-map $VERIFY/phone_map.csv --max-frames 256"
SSL="python3.11 scripts/real_data_adapters.py ssl --wav {wav} --out {out} --sr 24000 --max-frames 256 --d-model 192 --codebook 99"

echo "[verify] 1/7 真实特征提取"
python3.11 scripts/01_extract_features.py --config base --manifest "$VERIFY/manifest.jsonl" \
  --ssl-cmd "$SSL" --align-cmd "$ALIGN" --out "$VERIFY/feat"

echo "[verify] 2/7 审计"
python3.11 scripts/00_audit.py --config base --manifest "$FEAT" --out "$VERIFY/audit"

echo "[verify] 3/7 Step1 解码器"
python3.11 scripts/02_train_decoder.py --config base --manifest "$FEAT" --stats "$STATS" --steps 3 --out "$VERIFY/step1"

echo "[verify] 4/7 Step2 歌词入口"
python3.11 scripts/03_train_lyric_entry.py --config base --manifest "$FEAT" --stats "$STATS" --steps 3 \
  --ckpt "$VERIFY/step1/decoder.pt" --out "$VERIFY/step2"

echo "[verify] 5/7 Step3 联合微调 + Step4 消融 + Step5 可靠性"
python3.11 scripts/04_joint_finetune.py --config base --manifest "$FEAT" --stats "$STATS" --steps 3 \
  --ckpt "$VERIFY/step2/lyric_bridge.pt" --out "$VERIFY/step3"
python3.11 scripts/05_pairing_ablation.py --config base --manifest "$FEAT" --stats "$STATS" --steps 2 \
  --mode paired --ckpt "$VERIFY/step3/joint.pt" --out "$VERIFY/step4"
python3.11 scripts/06_uncertainty_check.py --config base --manifest "$FEAT" --stats "$STATS" \
  --ckpt "$VERIFY/step3/joint.pt" --out "$VERIFY/step5"

echo "[verify] 6/7 声码器（CPU 降配，避免 OOM）"
python3.11 scripts/07_train_vocoder.py --config base --manifest "$FEAT" --stats "$STATS" \
  --overrides train.batch_size=2 data.max_frames=64 vocoder.channels=64 --steps 3 --out "$VERIFY/voc"

echo "[verify] 7/7 部署推理"
python3.11 scripts/08_infer.py --config base --manifest "$FEAT" --stats "$STATS" \
  --ckpt "$VERIFY/step3/joint.pt" --out "$VERIFY/infer"

echo "[verify] 全部完成；详见 VALIDATION_REPORT.md"
