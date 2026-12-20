#!/usr/bin/env python3
"""r3 最小本地抽样数据构建（GTSinger Japanese + PJS；JVS-MuSiC 仅抽样记录）。

- 所有产物写 outputs/ablation_r3/data/（不覆盖 r2 产物，不改 manifests）。
- GTSinger：本机 D:/download/GTSinger/Japanese 每条 wav 同目录有 word JSON 精标，
  用 svs.data.align_convert.words_to_arrays 转统一 align（phn_dur=50Hz 帧）。
- PJS：D:/download/PJS_corpus_ver1.1/pjsNNN/{pjsNNN.lab,pjsNNN.mid,pjsNNN_song.wav}，
  用 lab_to_arrays + MIDI 转统一 align。
- JVS-MuSiC：本地无音素/谱面标注（DATA_FORMAT §4.3 已定性 audio_only），
  按约束不伪造对齐；仅抽样记录路径/时长，供报告说明为何不能进监督训练。
- seed 固定 1234；按 track 分组、每 track 最多 2 段，输出供 01_extract_features 使用。
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from svs.data.align_convert import lab_to_arrays, words_to_arrays  # noqa: E402
from svs.data.phone_map import load_phone_map  # noqa: E402


def _wav_dur(p):
    info = sf.info(str(p))
    return float(info.frames) / float(info.samplerate)


def _pad_align_to_wav(ids, durs, pitches, wav_path, pa_id=2):
    """把标签未覆盖的尾部间隙补为 PAU(2) 静音，使 sum(phn_dur)=floor(n_samples/480)。

    01_extract_features 的 slice_align_by_time 按音频整段落 200Hz 帧，数据契约要求
    round(cumsum(dur_ms->200Hz)) 与 valid_len 误差 <=1 帧；GTSinger word JSON 部分
    条目尾部无词（静音）会短 0.4s 左右。这里只补静音标签，不改任何有声标注。
    """
    info = sf.info(str(wav_path))
    t50_total = int(info.frames // int(round(info.samplerate / 50.0)))
    ids = list(np.asarray(ids).astype(np.int64))
    durs = list(np.asarray(durs).astype(np.float64))
    pitches = list(np.asarray(pitches).astype(np.float64))
    gap = float(t50_total) - float(sum(durs))
    if gap > 1e-6:
        if ids and ids[-1] in (1, 2):
            durs[-1] += gap
        else:
            ids.append(int(pa_id)); durs.append(gap); pitches.append(0.0)
    return (np.asarray(ids), np.asarray(durs, dtype=np.float32),
            np.asarray(pitches, dtype=np.float32))


def _save_align(out_root, source, item_id, ids, durs, pitches, note_source="score"):
    d = Path(out_root) / "align" / source
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{item_id}.npz"
    np.savez(p, phn_id=np.asarray(ids, dtype=np.int64),
             phn_dur=np.asarray(durs, dtype=np.float32),
             note_pitch=np.asarray(pitches, dtype=np.float32),
             note_source=np.array(str(note_source)))
    return str(p)


def build_gtsinger(root: Path, out_root: Path, rng, n_tracks: int, per_track: int):
    wavs = sorted(str(p) for p in (root / "Japanese").rglob("*.wav"))
    groups = collections.defaultdict(list)
    for w in wavs:
        parts = Path(w).parts
        i = parts.index("Japanese")
        singer, style, song = parts[i + 1], parts[i + 2], parts[i + 3]
        # GTSinger 的 Paired_Speech_Group 是朗读对照（note_pitch 全 0），不进 SVS 训练。
        if "Paired_Speech_Group" in parts:
            continue
        groups[(singer, song)].append(w)
    keys = sorted(groups)
    sel_tracks = [keys[i] for i in rng.choice(len(keys), size=min(n_tracks, len(keys)),
                                              replace=False)]
    rows = []
    pm = load_phone_map()
    singer_map = {"JA-Soprano-1": 6, "JA-Tenor-1": 7}
    for singer, song in sorted(sel_tracks):
        cand = groups[(singer, song)]
        # 同一曲目内按固定 rng 采样，最多 per_track 条
        idx = rng.choice(len(cand), size=min(per_track, len(cand)), replace=False)
        for j in sorted(int(x) for x in idx):
            wav = Path(cand[j])
            label = wav.with_suffix(".json")
            if not label.exists():
                continue
            words = json.load(open(label, "r", encoding="utf-8"))
            dur_sec = _wav_dur(wav)
            ids, dur, pitch, warns = words_to_arrays(words, pm, dur_sec=dur_sec,
                                                     time_base="auto")
            ids, dur, pitch = _pad_align_to_wav(ids, dur, pitch, wav)
            # id 必须唯一：同曲同 stem 可能在多种 style/组下重复，使用相对路径派生。
            rel = wav.relative_to(root / "Japanese").as_posix()
            safe = "gs_" + "".join(ch if ch.isalnum() or ch in "._-" else "_"
                                   for ch in rel[:-4])
            if len(safe) > 120:
                import hashlib
                safe = safe[:90] + "_" + hashlib.sha1(rel.encode("utf-8")).hexdigest()[:12]
            align = _save_align(out_root, "gtsinger_ja", safe, ids, dur, pitch, "score")
            rows.append({
                "id": safe, "audio_path": str(wav), "source": "gtsinger_ja",
                "singer_id": singer_map.get(singer, 6),
                "track_id": f"gtsinger|{singer}|{song}", "presegmented": 1,
                "alignment_level": 4, "clean_solo": 1, "has_lyrics": 1, "has_score": 1,
                "separation_artifact": 0, "bucket": "high",
                "duration_hours": round(dur_sec / 3600.0, 8),
                "label_path": str(label), "align_path": align,
                "note_source": "score", "label_sec": round(dur_sec, 4),
                "voiced_sec": round(float((dur[~np.isin(ids, [1, 2, 3, 4])]).sum() / 50.0), 4),
                "warn_count": len(warns),
            })
    return rows


def build_pjs(root: Path, out_root: Path, rng, n_tracks: int):
    dirs = sorted(p for p in root.iterdir()
                  if p.is_dir() and len(p.name) == 6 and p.name.startswith("pjs"))
    sel_idx = sorted(int(x) for x in rng.choice(len(dirs), size=min(n_tracks, len(dirs)),
                                                replace=False))
    rows = []
    pm = load_phone_map()
    for j in sel_idx:
        d = dirs[j]
        name = d.name
        wav = d / f"{name}_song.wav"
        lab = d / f"{name}.lab"
        mid = d / f"{name}.mid"
        if not (wav.exists() and lab.exists() and mid.exists()):
            continue
        dur_sec = _wav_dur(wav)
        ids, dur, pitch, warns = lab_to_arrays(str(lab), pm, "auto", str(mid),
                                               dur_sec=dur_sec)
        ids, dur, pitch = _pad_align_to_wav(ids, dur, pitch, wav)
        iid = f"pjs_{name}"
        align = _save_align(out_root, "pjs", iid, ids, dur, pitch, "score")
        rows.append({
            "id": iid, "audio_path": str(wav), "source": "pjs",
            "singer_id": 5, "track_id": f"pjs|{name}", "presegmented": 0,
            "alignment_level": 4, "clean_solo": 1, "has_lyrics": 1, "has_score": 1,
            "separation_artifact": 0, "bucket": "high",
            "duration_hours": round(dur_sec / 3600.0, 8),
            "label_path": str(lab), "midi_path": str(mid), "align_path": align,
            "note_source": "score", "label_sec": round(dur_sec, 4),
            "voiced_sec": round(float((dur[~np.isin(ids, [1, 2, 3, 4])]).sum() / 50.0), 4),
            "warn_count": len(warns),
        })
    return rows


def build_jvs_sample(root: Path, rng, n: int):
    wavs = sorted(str(p) for p in root.rglob("*.wav"))
    idx = sorted(int(x) for x in rng.choice(len(wavs), size=min(n, len(wavs)),
                                            replace=False))
    rows = []
    for i in idx:
        w = Path(wavs[i])
        rows.append({"audio_path": str(w), "duration_sec": round(_wav_dur(w), 4),
                     "excluded_reason": "no phoneme/score alignment in local corpus; "
                                        "DATA_FORMAT §4.3 audio_only"})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gtsinger", default="D:/download/GTSinger")
    ap.add_argument("--pjs", default="D:/download/PJS_corpus_ver1.1")
    ap.add_argument("--jvs", default="D:/download/jvs_music_ver1")
    ap.add_argument("--out", default="outputs/ablation_r3/data")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--gts-tracks", type=int, default=40)
    ap.add_argument("--gts-per-track", type=int, default=2)
    ap.add_argument("--pjs-tracks", type=int, default=40)
    ap.add_argument("--jvs-sample", type=int, default=8)
    args = ap.parse_args()
    rng = np.random.RandomState(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gts = build_gtsinger(Path(args.gtsinger), out, rng, args.gts_tracks, args.gts_per_track)
    pjs = build_pjs(Path(args.pjs), out, rng, args.pjs_tracks)
    jvs = build_jvs_sample(Path(args.jvs), rng, args.jvs_sample)
    rows = gts + pjs
    # 稳定排序（按 source, track_id, id），确保数据顺序可复现
    rows.sort(key=lambda r: (r["source"], r["track_id"], r["id"]))
    with open(out / "manifest_audio.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "jvs_sample.jsonl", "w", encoding="utf-8") as fh:
        for r in jvs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "seed": args.seed,
        "n_items": len(rows),
        "n_tracks": len({r["track_id"] for r in rows}),
        "by_source": dict(collections.Counter(r["source"] for r in rows)),
        "tracks_by_source": {s: len({r["track_id"] for r in rows if r["source"] == s})
                             for s in sorted({r["source"] for r in rows})},
        "audio_hours": round(sum(r["duration_hours"] for r in rows), 4),
        "gtsinger_tracks": args.gts_tracks,
        "gtsinger_per_track": args.gts_per_track,
        "pjs_tracks": args.pjs_tracks,
        "jvs_sampled": len(jvs),
        "jvs_excluded": True,
        "jvs_excluded_reason": "no alignment labels; cannot enter supervised SVS manifest",
        "world_backend": "torchscriptworld",
    }
    json.dump(summary, open(out / "sample_summary.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
