#!/bin/bash
# r4 smoke：验证 torchaudio 缺失修复后的 speaker cache 构建 + 资源完整性（不对 r3 产物做任何写入）
exec > /public/home/henley/smoke_bw_r4.log 2>&1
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
CODE=/public/home/henley/nonauto-svs-code-r4

mkdir -p "$CODE"
tar -xzf /public/home/henley/svs-code-r4.tar.gz -C "$CODE"
rm -f "$CODE/pretrained"; ln -sfn /public/home/henley/pretrained "$CODE/pretrained"
cd "$CODE"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

run_py() {
  LD_LIBRARY_PATH=$HLP "$LOADER" --library-path "$GLP" "$PY" "$@"
}

echo "=== PREFLIGHT ==="
wc -l "$MAN"
sha256sum pretrained/speaker/eres2netv2/pretrained_eres2netv2.ckpt
grep -n "kaldi_fbank\|_HAS_TORCHAUDIO" svs/speaker/backend.py | head -5

echo "=== MANIFEST SOURCE CHECK ==="
run_py - <<'PY'
import json, os
import numpy as np

man = "/work1/share/henley979/svs-data/feat15h/manifest.jsonl"
rows = [json.loads(l) for l in open(man, encoding="utf-8") if l.strip()]
print("rows", len(rows))
missing, npz_no_wav = [], []
for i, r in enumerate(rows):
    ok = False
    for k in ("wav_path", "audio_path"):
        p = r.get(k)
        if p and os.path.isfile(str(p)):
            ok = True
            break
    fp = r.get("feature_path")
    if fp and os.path.isfile(str(fp)):
        ok = True
        d = np.load(str(fp), allow_pickle=False)
        if "wav" not in d.files:
            npz_no_wav.append((i, list(d.files)[:6]))
    if not ok:
        missing.append((i, r.get("id"), fp, r.get("audio_path")))
print("missing_sources", len(missing), missing[:3])
print("npz_wo_wav", len(npz_no_wav), npz_no_wav[:3])
PY

echo "=== GPU PREFLIGHT ==="
hostname
LD_LIBRARY_PATH=$HLP "$LOADER" --library-path "$GLP" "$PY" - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device0", torch.cuda.get_device_name(0))
    print("fft_ok", float(torch.fft.rfft(torch.zeros(512)).abs().sum()))
PY

echo "=== SPEAKER CACHE SMOKE (200 rows) ==="
rm -rf "$CODE/outputs/speaker_cache_smoke"
run_py scripts/24_extract_speaker_cache.py --backend eres2netv2 \
  --manifest "$MAN" --config 15h --device cuda --limit 200 \
  --output "$CODE/outputs/speaker_cache_smoke" || { echo CACHE_SMOKE_FAILED; exit 1; }
ls -la "$CODE/outputs/speaker_cache_smoke"
run_py - <<'PY'
import json, numpy as np
d = "/public/home/henley/nonauto-svs-code-r4/outputs/speaker_cache_smoke"
meta = json.load(open(d + "/metadata.json"))
emb = np.load(d + "/embeddings.npy")
print("meta", json.dumps({k: meta[k] for k in ("backend", "frontend_version", "weight_sha256", "num_rows")}, ensure_ascii=False))
print("emb", emb.shape, emb.dtype, "norm_mean", float(np.linalg.norm(emb, axis=1).mean()))
PY
echo SMOKE_DONE
date
