#!/bin/bash
# 收集 step3_joint_bw_r2 训练产物 → /public/share/henley979/bw_out_r2（云存储/share 根目录）
exec > /public/home/henley/collect_bw_r2.log 2>&1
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

echo "=== TRAIN_EXIT / 完成标记 ==="
grep -a "TRAIN_EXIT=\|TRAIN_SCRIPT_DONE\|step3\] 完成\|best_val" /public/home/henley/train_bw_r2.log | tail -20

LD_LIBRARY_PATH=$HLP "$LOADER" --library-path "$GLP" "$PY" - <<'PY'
import json, os, shutil, hashlib, torch

OUT = "/work1/share/henley979/svs-data/out/step3_joint_bw_r2"
DST = "/public/share/henley979/bw_out_r2"
os.makedirs(DST, exist_ok=True)

st = json.load(open(os.path.join(OUT, "train_stats.json"), encoding="utf-8"))
summary = {}
for k, v in st.items():
    if isinstance(v, (int, float, str, bool)) or v is None:
        summary[k] = v
vh = st.get("val_history") or []
summary["_val_points"] = len(vh)
if vh:
    summary["_val_first"] = vh[0]
    summary["_val_last"] = vh[-1]
    summary["_val_every6"] = vh[::6]
aud = st.get("audits", {}) or {}
rf = aud.get("ref_fallback", {}) or {}
summary["_ref_fallback_overall"] = rf.get("overall")
pa = aud.get("params", {}) or {}
if isinstance(pa, dict):
    summary["_param_totals"] = {k: pa.get(k) for k in
        ("total", "trainable", "frozen", "n_params", "n_trainable", "n_frozen")
        if k in pa} or {k: v for k, v in pa.items() if isinstance(v, (int, float, str))}
json.dump(summary, open(os.path.join(DST, "summary_bw_r2.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False, default=str)
print("SUMMARY_JSON_BEGIN")
print(json.dumps({k: v for k, v in summary.items() if not k.startswith("_val_every")},
                 ensure_ascii=False, default=str))
print("SUMMARY_JSON_END")

ck = torch.load(os.path.join(OUT, "best.pt"), map_location="cpu", weights_only=False)
print("ckpt top-level keys:", list(ck.keys()) if isinstance(ck, dict) else type(ck))
if isinstance(ck, dict):
    model = ck.get("model", ck.get("state_dict", ck))
    torch.save({
        "model": model,
        "step": ck.get("step"),
        "best_val_metric": ck.get("best_val_metric"),
        "best_val_metric_key": ck.get("best_val_metric_key"),
        "source": "step3_joint_bw_r2/best.pt (job 1477100)",
    }, os.path.join(DST, "best_model_only.pt"))

for f in ["best.pt", "joint.pt", "train_stats.json",
          "param_audit.json", "ref_fallback_audit.json"]:
    src = os.path.join(OUT, f)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(DST, f))
shutil.copy2("/public/home/henley/train_bw_r2.log",
             os.path.join(DST, "train_bw_r2.log"))

print("=== DST 清单（大小 + sha256） ===")
for f in sorted(os.listdir(DST)):
    p = os.path.join(DST, f)
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    print(f, os.path.getsize(p), h.hexdigest())
print("COLLECT_DONE")
PY
echo COLLECT_EXIT=$?
date
