"""汇总 r3 五个 400-step 消融的 train/val 轨迹（只读 runs/*/train_stats.json +
train_history.json，生成 summary json/markdown）。"""
import json
import os

RUNS = {
    "A_gt_dur_400": "A: GT duration only",
    "B_pred_dur_400": "B: p_pred_dur=1.0 (forced)",
    "C_mask_pred_dur_400": "C: B + mask boundary/voicing on pred-dur",
    "D_cap05_pred_dur_400": "D: p_pred_dur=0.5 (capped)",
    "E_pretrain_gt200_pred400": "E: 200 GT steps then pred-dur=1",
    "F_mask_plus_cap05_400": "F: p_pred_dur=0.5 + mask boundary/voicing",
}
KEYS = ["loss", "mel_l1", "delta1", "delta2", "short", "boundary", "f0_raw",
        "voicing", "duration", "grad_norm"]
VAL_KEYS = ["loss", "mel_l1", "boundary", "voicing", "f0_raw", "duration",
            "boundary_f1", "boundary_pos_loss", "boundary_neg_loss",
            "voicing_f1", "mel_mae_db"]
CONDITIONS = ["gt_dur_gt_f0", "gt_dur_pred_f0", "pred_dur_gt_f0", "pred_dur_pred_f0"]


def load_run(name):
    d = os.path.join("outputs/ablation_r3/runs", name)
    st = json.load(open(os.path.join(d, "train_stats.json"), encoding="utf-8"))
    hp = os.path.join(d, "train_history.json")
    hist = json.load(open(hp, encoding="utf-8")) if os.path.exists(hp) else {}
    return st, hist


def at(lst, idx):
    if not lst:
        return None
    i = min(max(int(idx), 0), len(lst) - 1)
    return round(float(lst[i]), 5)


out = {"runs": {}, "summary": {}}
for name, desc in RUNS.items():
    st, hist = load_run(name)
    n = int(st.get("steps", 0))
    val_points = []
    for v in st.get("val_history", []):
        m = v.get("metrics", {})
        row = {"step": v.get("step"), "condition": v.get("condition"),
               "primary": v.get("primary"), "metrics": {}}
        for c in CONDITIONS:
            row["metrics"][c] = {k: round(float(m.get(c + "/" + k)), 5)
                                 for k in VAL_KEYS if (c + "/" + k) in m}
        val_points.append(row)
    train_at = {}
    for key in KEYS:
        lst = hist.get(key, [])
        if lst:
            train_at[key] = {str(i): at(lst, i - 1) for i in [1, 100, 200, 300, 400]
                             if i <= len(lst)}
    # actual fraction of pred-dur steps and mean train metrics in last 100 steps
    upd = hist.get("use_pred_dur", [])
    pred_frac = round(sum(1 for x in upd if float(x) > 0.5) / max(1, len(upd)), 4)
    tail = {}
    for key in KEYS:
        lst = hist.get(key, [])
        if lst:
            seg = [float(x) for x in lst[-100:]]
            tail[key] = round(sum(seg) / len(seg), 5)
    out["runs"][name] = {
        "desc": desc, "steps": n, "elapsed_sec": st.get("elapsed_sec"),
        "sec_per_step": st.get("sec_per_step"),
        "best_val_metric": st.get("best_val_metric"),
        "best_val_step": st.get("best_val_step"),
        "pred_dur_step_fraction": pred_frac,
        "train_at": train_at, "train_tail100": tail, "val": val_points,
    }
    # compact table row for primary gt_dur_pred_f0
    prim = {}
    for v in val_points:
        if v["condition"] == "gt_dur_pred_f0":
            prim[str(v["step"])] = v["metrics"].get("gt_dur_pred_f0", {})
    out["summary"][name] = {
        "desc": desc, "elapsed_sec": round(float(st.get("elapsed_sec") or 0), 1),
        "pred_dur_step_fraction": pred_frac,
        "train_tail100": tail,
        "val_gt_dur_pred_f0": prim,
    }

os.makedirs("outputs/ablation_r3", exist_ok=True)
with open("outputs/ablation_r3/summary.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)

lines = ["# r3 400-step 消融结果摘要", ""]
for name, s in out["summary"].items():
    lines.append(f"## {name} — {s['desc']}")
    lines.append(f"- steps=400, elapsed={s['elapsed_sec']}s, "
                 f"actual_pred_dur_step_fraction={s['pred_dur_step_fraction']}")
    t = s["train_tail100"]
    lines.append("- train mean last 100: " + ", ".join(
        f"{k}={t[k]}" for k in ["loss", "mel_l1", "boundary", "voicing", "f0_raw", "duration", "grad_norm"]
        if k in t))
    for step in sorted(s["val_gt_dur_pred_f0"], key=int):
        m = s["val_gt_dur_pred_f0"][step]
        lines.append(f"- val@{step} gt_dur_pred_f0: " + ", ".join(
            f"{k}={m[k]}" for k in ["loss", "mel_l1", "boundary", "voicing", "f0_raw",
                                    "duration", "boundary_f1", "voicing_f1"]
            if k in m))
    lines.append("")
with open("outputs/ablation_r3/summary.md", "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print("\n".join(lines))
