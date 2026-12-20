#!/bin/bash
# 从 train_stats.json 抽取 60 点验证轨迹 + 分组明细，压成小结果文件
exec > /public/home/henley/analyze_bw_r2.log 2>&1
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

LD_LIBRARY_PATH=$HLP "$LOADER" --library-path "$GLP" "$PY" - <<'PY'
import json, os
CAND = ["/work1/share/henley979/svs-data/out/step3_joint_bw_r2/train_stats.json",
        "/public/share/henley979/bw_out_r2/train_stats.json"]
st = None; SRC = None
for p in CAND:
    if os.path.exists(p):
        st = json.load(open(p, encoding="utf-8")); SRC = p; break
if st is None:
    print("NO_TRAIN_STATS"); raise SystemExit(1)
print("SRC:", SRC)
print("TOP_KEYS:", list(st.keys()))
vh = st.get("val_history") or []
print("N_VAL:", len(vh))

def g(m, *names):
    for n in names:
        if n in m:
            return m[n]
    return None

KEYS = [
    ("loss",      ["gt_dur_pred_f0/loss", "gt_dur_pred_f0/total"]),
    ("mel_l1",    ["gt_dur_pred_f0/mel_l1", "gt_dur_pred_f0/mcep_l1"]),
    ("f0_raw",    ["gt_dur_pred_f0/f0_raw", "gt_dur_pred_f0/f0"]),
    ("voicing",   ["gt_dur_pred_f0/voicing"]),
    ("duration",  ["gt_dur_pred_f0/duration"]),
    ("boundary",  ["gt_dur_pred_f0/boundary"]),
    ("gdgf_loss", ["gt_dur_gt_f0/loss", "gt_dur_gt_f0/total"]),
    ("gdgf_mel",  ["gt_dur_gt_f0/mel_l1", "gt_dur_gt_f0/mcep_l1"]),
    ("gdgf_f0c",  ["gt_dur_gt_f0/f0_corr"]),
    ("gdgf_vf1",  ["gt_dur_gt_f0/voicing_f1"]),
    ("pdgf_loss", ["pred_dur_gt_f0/loss", "pred_dur_gt_f0/total"]),
    ("pdgf_f0",   ["pred_dur_gt_f0/f0_raw", "pred_dur_gt_f0/f0"]),
    ("pdpf_loss", ["pred_dur_pred_f0/loss", "pred_dur_pred_f0/total"]),
    ("pdpf_mel",  ["pred_dur_pred_f0/mel_l1", "pred_dur_pred_f0/mcep_l1"]),
]
traj = []
for p in vh:
    m = p.get("metrics", {})
    row = {"step": p.get("step"), "primary": p.get("primary")}
    for short, names in KEYS:
        v = g(m, *names)
        if isinstance(v, float):
            v = round(v, 5)
        row[short] = v
    traj.append(row)

gk = []
if vh:
    gk = [k for k in vh[0].get("metrics", {})
          if "source" in k.lower() or "singer" in k.lower()]
print("GROUP_METRIC_KEYS:", gk[:40])

aud = st.get("audits", {}) or {}
rf = aud.get("ref_fallback", {}) or {}

def slim(d, n=200):
    if isinstance(d, dict):
        out = {}
        for k, v in list(d.items())[:n]:
            if isinstance(v, dict) and "overall" in v:
                out[k] = v["overall"]
            else:
                out[k] = v
        return out
    return d

out = {"src": SRC, "top_keys": list(st.keys()), "n_val": len(vh),
       "group_metric_keys": gk[:40],
       "ref_fallback_overall": rf.get("overall"),
       "per_singer": slim(rf.get("per_singer")),
       "per_source": slim(rf.get("per_source")),
       "traj": traj}
dst = "/public/home/henley/analysis_bw_r2_result.json"
json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("WROTE_RESULT bytes:", os.path.getsize(dst))
print("TRAJ_FIRST3:", json.dumps(traj[:3]))
print("TRAJ_LAST3:", json.dumps(traj[-3:]))
print("ANALYZE_DONE")
PY
echo ANALYZE_EXIT=$?
date
