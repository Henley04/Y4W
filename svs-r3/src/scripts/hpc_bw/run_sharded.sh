#!/bin/bash
# 分片并行特征提取（01 本身单线程）：NS 进程并行 + 全局精确合并
exec > /public/home/henley/pipeline3.log 2>&1
exec 2>&1
set -x
date

NS=${NS:-32}
CODE=/public/home/henley/nonauto-svs-code
PY=/public/home/henley/pyenv310/bin/python
WORK=/work1/share/henley979/svs-data/feat_parts
FEAT=/work1/share/henley979/svs-data/feat15h

source /opt/dtk-25.04.4/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NSHARDS=$NS

rm -rf $WORK
mkdir -p $WORK/shards
mkdir -p $FEAT
# 清空最终目录，避免旧单线程作业的 npz（item_XXXXX）与新分片产物（sXX_item_XXXXX）混在一起
rm -rf $FEAT/npz $FEAT/manifest.jsonl $FEAT/stats.json
cd $CODE

echo "=== PHASE0: split manifest by track ==="
$PY /public/home/henley/split_shards.py $NS
echo SPLIT_EXIT=$?

echo "=== PHASE1: ${NS}-way parallel extraction ==="
seq -w 0 $((NS - 1)) | xargs -P "$NS" -I{} bash -c '
  P=/public/home/henley/pyenv310/bin/python
  W=/work1/share/henley979/svs-data/feat_parts
  /public/home/henley/pyenv310/bin/python '"$CODE"'/scripts/01_extract_features.py \
    --config 15h --manifest $W/shards/shard_{}.jsonl --out $W/part_{} --no-ssl \
    > $W/log_{}.txt 2>&1
  echo "shard {} exit=$?"
'
echo PHASE1_EXIT=$?

echo "=== PHASE1b: per-shard status ==="
for f in $WORK/log_*.txt; do
  n=$(ls "$WORK/part_$(basename "$f" .txt | sed 's/log_//')/npz/" 2>/dev/null | wc -l)
  echo "$(basename "$f"): npz=$n $(grep -c '写出' "$f" 2>/dev/null || true)"
done

echo "=== PHASE2: parallel merge (global ctrl_norm + stats) ==="
NSHARDS=$NS NPROC=$NS $PY /public/home/henley/finalize_merge_par.py
echo MERGE_EXIT=$?

echo "=== PHASE3: verify ==="
wc -l $FEAT/manifest.jsonl 2>/dev/null
ls $FEAT/npz 2>/dev/null | wc -l
du -sh $FEAT 2>/dev/null
head -c 400 $FEAT/stats.json 2>/dev/null
echo
echo PIPELINE3_DONE
date
