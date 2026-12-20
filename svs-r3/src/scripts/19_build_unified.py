#!/usr/bin/env python3
"""构建统一数据格式（Layer 0 manifest + align npz + inventory）。

把本地 `datasets/` 中所有有可用标注的数据集统一转换为：
  - `_converted/manifest.jsonl`          : 可训练/可对齐的 SVS 样本（含 align_path）
  - `_converted/manifest_audio_only.jsonl`: 有歌声但缺音素/谱面标注（JVS-MuSiC / jaCappella）
  - `_converted/manifest_speech.jsonl`   : 语音辅助（JVNV，非 SVS）
  - `_converted/align/<source>/<id>.npz` : phn_id/phn_dur(50Hz 帧)/note_pitch
  - `_converted/inventory.json`          : 逐数据集统计、链接、可用时长
  - `_converted/singer_map.json`         : 稳定的伪歌手 ID 映射

转换核心复用 `svs/data/align_convert.py`（与 `scripts/18_convert_align.py` 同源）：
  Kiritan 秒制 lab+MIDI / Namine/ONIKU 100ns lab+MIDI / PJS 手工 lab+MIDI /
  JSUT-song HTS full-context lab / SoulX ms metadata / GTSinger Japanese metadata /
  jaCappella SVS MusicXML+歌词（F0 偏移对齐，见 svs/data/jacappella_convert.py）。
按用户 2026-12-19 指令，ja-singing-phoneme-annotated 明确排除、不进入清单与统计。
JVS-MuSiC（无标注）只进 audio_only 清单并在 inventory 如实标注。
`scripts/20_validate_unified.py` 独立回放原始标注核对转换结果（音素为准）。

用法：
  python3 scripts/19_build_unified.py
  python3 scripts/19_build_unified.py --datasets datasets --out datasets/_converted
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from svs.data.align_convert import (  # noqa: E402
    ALIGN_FPS, REST_IDS, gtsinger_official_item_to_arrays, hts_label_to_arrays,
    lab_to_arrays, soulx_entry_to_arrays, words_to_arrays,
)
from svs.data.phone_map import load_phone_map  # noqa: E402

REPO_LINKS = {
    "kiritan_singing": "https://www.modelscope.cn/datasets/syxppp/kiritan_singing",
    "namine-ritsu-singing-db": "https://www.modelscope.cn/datasets/syxppp/namine-ritsu-singing-db",
    "oniku-kurumi-utagoe-db": "https://www.modelscope.cn/datasets/syxppp/oniku-kurumi-utagoe-db",
    "jaCappella": "https://www.modelscope.cn/datasets/syxppp/jaCappella",
    "jvnv": "https://www.modelscope.cn/datasets/syxppp/jvnv",
    "PJS_corpus_ver1.1": "https://www.modelscope.cn/datasets/syxppp/PJS_corpus_ver1.1",
    "jsut-song": "https://www.modelscope.cn/datasets/syxppp/jsut-song",
    "jvs_music_ver1": "https://www.modelscope.cn/datasets/syxppp/jvs_music_ver1",
    "soulx-singer-jp-data": "https://www.modelscope.cn/datasets/syxppp/soulx-singer-jp-data",
    "ja-singing-phoneme-annotated": "https://www.modelscope.cn/datasets/syxppp/ja-singing-phoneme-annotated",
    "GTSinger": "https://www.modelscope.cn/datasets/AI-ModelScope/GTSinger",
}

# 稳定伪歌手 ID 基址（与 01d 的非连续 singer_id 映射兼容；按数据集分块避免碰撞）
SINGER_BASE = {
    "kiritan": 1,
    "namine": 2,
    "oniku": 3,
    "jsut_song": 4,
    "pjs": 5,
    "gtsinger_ja": 6,
    "jaCappella": 200,
    "soulx_ms": 1000,
    "jvs_music": 4000,
    "jvnv": 5000,
}


def _safe(s):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(s))


def _wav_dur(path):
    import soundfile as sf
    try:
        info = sf.info(path)
        return info.frames / float(info.samplerate)
    except Exception:
        return 0.0


def _save_align(out_dir, source, item_id, ids, durs, pitches, note_source="score"):
    d = os.path.join(out_dir, "align", _safe(source))
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, _safe(item_id) + ".npz")
    np.savez(path, phn_id=np.asarray(ids, dtype=np.int64),
             phn_dur=np.asarray(durs, dtype=np.float32),
             note_pitch=np.asarray(pitches, dtype=np.float32),
             note_source=np.array(str(note_source)))
    return path


def _stats_arrays(ids, durs):
    ids = np.asarray(ids)
    durs = np.asarray(durs, dtype=np.float64)
    label_s = float(durs.sum() / ALIGN_FPS)
    voiced_s = float(durs[~np.isin(ids, list(REST_IDS))].sum() / ALIGN_FPS)
    return label_s, voiced_s


class Collector:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.manifest = []
        self.audio_only = []
        self.speech = []
        self.stats = collections.defaultdict(lambda: {
            "items": 0, "label_hours": 0.0, "voiced_hours": 0.0,
            "wav_hours": 0.0, "unique_tracks": set(), "track_voiced": {},
            "notes": set(),
        })

    def add_svs(self, *, id, source, audio_path, track_id, singer_id, alignment_level,
                label_path, align_path, note_source="score", bucket=None,
                clean_solo=1, has_lyrics=1, has_score=1, is_augmentation=0,
                duplicate=0, presegmented=0, notes="", label_s=0.0, voiced_s=0.0,
                extra=None):
        dur_s = _wav_dur(audio_path)
        if bucket is None:
            bucket = "high" if alignment_level >= 3 else ("mid" if alignment_level == 2 else "low")
        item = {
            "id": id, "audio_path": os.path.abspath(audio_path),
            "track_id": track_id, "singer_id": int(singer_id),
            "source": source, "presegmented": int(presegmented),
            "duration_hours": round(dur_s / 3600.0, 8),
            "duration_sec": round(dur_s, 4),
            "clean_solo": int(clean_solo), "has_lyrics": int(has_lyrics),
            "has_score": int(has_score), "separation_artifact": 0,
            "alignment_level": int(alignment_level), "bucket": bucket,
            "phoneme_aligned": 1, "alignment_status": "phoneme_aligned",
            "label_path": os.path.abspath(label_path) if label_path else None,
            "align_path": os.path.abspath(align_path),
            "note_source": note_source,
            "is_augmentation": int(is_augmentation), "duplicate": int(duplicate),
            "label_sec": round(label_s, 4), "voiced_sec": round(voiced_s, 4),
        }
        if extra:
            item.update(extra)
        self.manifest.append(item)
        st = self.stats[source]
        st["items"] += 1
        st["wav_hours"] += dur_s / 3600.0
        st["label_hours"] += label_s / 3600.0
        st["voiced_hours"] += voiced_s / 3600.0
        st["unique_tracks"].add(track_id)
        st["track_voiced"][track_id] = max(st["track_voiced"].get(track_id, 0.0), voiced_s)
        if notes:
            st["notes"].add(notes)
        return item

    def add_audio_only(self, *, id, source, audio_path, track_id, singer_id,
                       alignment_level=0, has_lyrics=0, has_score=0,
                       label_path=None, notes="", variant=0, bucket=None):
        dur_s = _wav_dur(audio_path)
        if bucket is None:
            bucket = "low"
        item = {
            "id": id, "audio_path": os.path.abspath(audio_path),
            "track_id": track_id, "singer_id": int(singer_id),
            "source": source, "presegmented": 0,
            "duration_hours": round(dur_s / 3600.0, 8),
            "duration_sec": round(dur_s, 4),
            "clean_solo": 0, "has_lyrics": int(has_lyrics),
            "has_score": int(has_score), "separation_artifact": 0,
            "alignment_level": int(alignment_level), "bucket": bucket,
            "phoneme_aligned": 0, "alignment_status": "needs_alignment",
            "label_path": os.path.abspath(label_path) if label_path else None,
            "align_path": None, "note_source": "none",
            "is_augmentation": int(variant), "duplicate": 0,
        }
        self.audio_only.append(item)
        st = self.stats[source]
        st["items"] += 1
        st["wav_hours"] += dur_s / 3600.0
        st["unique_tracks"].add(track_id)
        if notes:
            st["notes"].add(notes)
        return item

    def add_speech(self, *, id, source, audio_path, speaker, text="", nv_label=None):
        dur_s = _wav_dur(audio_path)
        item = {
            "id": id, "audio_path": os.path.abspath(audio_path),
            "track_id": f"{source}|{speaker}", "speaker": speaker,
            "source": source, "duration_hours": round(dur_s / 3600.0, 8),
            "duration_sec": round(dur_s, 4),
            "has_lyrics": 0, "has_score": 0, "alignment_level": 0,
            "phoneme_aligned": 0, "alignment_status": "speech_only",
            "text": text, "nv_label_path": nv_label,
        }
        self.speech.append(item)
        st = self.stats[source]
        st["items"] += 1
        st["wav_hours"] += dur_s / 3600.0
        st["unique_tracks"].add(item["track_id"])
        return item


# ---------------------------------------------------------------------------
# 各数据集构造器
# ---------------------------------------------------------------------------

def build_kiritan(c, root, pm, singer_map):
    base_wav = glob.glob(os.path.join(root, "_extracted/kiritan_singing/**/wav/*.wav"), recursive=True)
    n_skip = 0
    for wav in sorted(base_wav):
        stem = os.path.splitext(os.path.basename(wav))[0]
        base = os.path.dirname(os.path.dirname(wav))
        lab = os.path.join(base, "mono_label", stem + ".lab")
        mid = os.path.join(base, "midi_label", stem + ".mid")
        if not (os.path.exists(lab) and os.path.exists(mid)):
            n_skip += 1
            continue
        ids, dur, pit, warns = lab_to_arrays(lab, pm, "auto", mid, dur_sec=_wav_dur(wav))
        label_s, voiced_s = _stats_arrays(ids, dur)
        iid = f"kiritan_{stem}"
        ap = _save_align(c.out_dir, "kiritan", iid, ids, dur, pit, "score")
        singer_map.setdefault("kiritan", {})["kiritan"] = SINGER_BASE["kiritan"]
        c.add_svs(id=iid, source="kiritan", audio_path=wav, track_id=f"kiritan|{stem}",
                  singer_id=SINGER_BASE["kiritan"], alignment_level=4,
                  label_path=lab, align_path=ap, note_source="score",
                  label_s=label_s, voiced_s=voiced_s,
                  extra={"midi_path": os.path.abspath(mid)})
    return {"skipped": n_skip}


def build_namine(c, root, pm, singer_map):
    root_n = os.path.join(root, "_extracted/namine-ritsu-singing-db")
    pkgs = sorted(d for d in glob.glob(os.path.join(root_n, "*")) if os.path.isdir(d))
    tag_of = lambda name: ("normal" if "Normal" in name else
                           "soft" if "Soft" in name else
                           "ver202" if "Ver2.0.2" in name else
                           "ver2" if "Ver2" in name else "v1")
    for pkg in pkgs:
        tag = tag_of(os.path.basename(pkg))
        for wav in sorted(glob.glob(os.path.join(pkg, "**/*.wav"), recursive=True)):
            stem = os.path.splitext(wav)[0]
            lab, mid = stem + ".lab", stem + ".mid"
            if not (os.path.exists(lab) and os.path.exists(mid)):
                continue
            song = os.path.basename(os.path.dirname(wav))
            norm = re.sub(r"_(normal|soft)$", "", song)
            norm = re.sub(r"[+-]\d*$", "", norm).rstrip("+-")
            ids, dur, pit, warns = lab_to_arrays(lab, pm, "auto", mid, dur_sec=_wav_dur(wav))
            label_s, voiced_s = _stats_arrays(ids, dur)
            # 分类：ver2 为主版本；ver202 是与 ver2 同曲同长的重复包；其余为同曲声库/移调增强
            is_dup = 1 if tag == "ver202" else 0
            is_aug = 1 if tag in ("normal", "soft", "v1") else 0
            iid = f"namine_{tag}_{_safe(song)}"
            ap = _save_align(c.out_dir, "namine_" + tag, iid, ids, dur, pit, "score")
            c.add_svs(id=iid, source="namine", audio_path=wav,
                      track_id=f"namine|{norm}", singer_id=SINGER_BASE["namine"],
                      alignment_level=4, label_path=lab, align_path=ap,
                      note_source="score", is_augmentation=is_aug, duplicate=is_dup,
                      label_s=label_s, voiced_s=voiced_s,
                      notes=f"variant={tag}",
                      extra={"midi_path": os.path.abspath(mid), "variant": tag})
    singer_map["namine"] = {"namine": SINGER_BASE["namine"]}
    return {}


def build_oniku(c, root, pm, singer_map):
    for wav in sorted(glob.glob(os.path.join(root, "_extracted/oniku-kurumi-utagoe-db/**/*.wav"), recursive=True)):
        stem = os.path.splitext(wav)[0]
        lab, mid = stem + ".lab", stem + ".mid"
        if not (os.path.exists(lab) and os.path.exists(mid)):
            continue
        song = os.path.basename(os.path.dirname(wav))
        ids, dur, pit, warns = lab_to_arrays(lab, pm, "auto", mid, dur_sec=_wav_dur(wav))
        label_s, voiced_s = _stats_arrays(ids, dur)
        iid = f"oniku_{_safe(song)}"
        ap = _save_align(c.out_dir, "oniku", iid, ids, dur, pit, "score")
        c.add_svs(id=iid, source="oniku", audio_path=wav,
                  track_id=f"oniku|{song}", singer_id=SINGER_BASE["oniku"],
                  alignment_level=4, label_path=lab, align_path=ap,
                  note_source="score", label_s=label_s, voiced_s=voiced_s,
                  extra={"midi_path": os.path.abspath(mid)})
    singer_map["oniku"] = {"oniku": SINGER_BASE["oniku"]}
    return {}


def build_jsut(c, root, pm, singer_map):
    lab_root = None
    for d in glob.glob(os.path.join(root, "_extracted/jsut-song/**/todai_child"), recursive=True):
        if os.path.isdir(d) and glob.glob(os.path.join(d, "*.lab")):
            lab_root = d
            break
    wav_root = None
    for d in glob.glob(os.path.join(root, "_extracted/jsut-song/**/wav"), recursive=True):
        if glob.glob(os.path.join(d, "*.wav")):
            wav_root = d
            break
    if not lab_root or not wav_root:
        return {"skipped": "missing jsut dirs"}
    n_skip = 0
    for lab in sorted(glob.glob(os.path.join(lab_root, "*.lab"))):
        sid = os.path.splitext(os.path.basename(lab))[0]
        wav = os.path.join(wav_root, sid + ".wav")
        if not os.path.exists(wav):
            n_skip += 1
            continue
        ids, dur, pit, warns = hts_label_to_arrays(lab, pm, "auto")
        label_s, voiced_s = _stats_arrays(ids, dur)
        iid = f"jsut_{sid}"
        ap = _save_align(c.out_dir, "jsut_song", iid, ids, dur, pit, "score")
        c.add_svs(id=iid, source="jsut_song", audio_path=wav,
                  track_id=f"jsut|{sid}", singer_id=SINGER_BASE["jsut_song"],
                  alignment_level=3, label_path=lab, align_path=ap,
                  note_source="score", label_s=label_s, voiced_s=voiced_s)
    singer_map["jsut_song"] = {"jsut_song": SINGER_BASE["jsut_song"]}
    return {"skipped": n_skip}


def build_pjs(c, root, pm, singer_map):
    labs = glob.glob(os.path.join(root, "_extracted/PJS_corpus_ver1.1/**/pjs-manual-labels-main/lab/pjs*.lab"),
                     recursive=True)
    if not labs:
        return {"skipped": "missing PJS manual labels"}
    base = os.path.dirname(os.path.dirname(os.path.dirname(labs[0])))
    corpus = os.path.join(base, "PJS_corpus_ver1.1")
    for lab in sorted(labs):
        sid = os.path.splitext(os.path.basename(lab))[0]
        wav = os.path.join(corpus, sid, sid + "_song.wav")
        mid = os.path.join(corpus, sid, sid + ".mid")
        if not (os.path.exists(wav) and os.path.exists(mid)):
            continue
        ids, dur, pit, warns = lab_to_arrays(lab, pm, "auto", mid, dur_sec=_wav_dur(wav))
        label_s, voiced_s = _stats_arrays(ids, dur)
        iid = f"pjs_{sid}"
        ap = _save_align(c.out_dir, "pjs", iid, ids, dur, pit, "score")
        c.add_svs(id=iid, source="pjs", audio_path=wav, track_id=f"pjs|{sid}",
                  singer_id=SINGER_BASE["pjs"], alignment_level=4,
                  label_path=lab, align_path=ap, note_source="score",
                  label_s=label_s, voiced_s=voiced_s,
                  extra={"midi_path": os.path.abspath(mid)})
    singer_map["pjs"] = {"pjs": SINGER_BASE["pjs"]}
    return {}


def build_gtsinger_ja(c, root, pm, singer_map):
    """GTSinger 原始仓库日语部分（processed/Japanese/metadata.json 2000 条）。"""
    base = os.path.join(root, "GTSinger")
    meta_path = os.path.join(base, "processed/Japanese/metadata.json")
    if not os.path.exists(meta_path):
        return {"skipped": "missing GTSinger processed/Japanese/metadata.json"}
    meta = json.load(open(meta_path, "r", encoding="utf-8"))
    if not isinstance(meta, list):
        return {"skipped": "GTSinger metadata not a list"}
    singers = sorted({str(e.get("singer", "")).split("#")[0] for e in meta if e.get("singer")})
    if not singers:
        singers = sorted({str(e.get("item_name", "")).split("#")[1] for e in meta
                          if len(str(e.get("item_name", "")).split("#")) > 1})
    smap = {s: SINGER_BASE["gtsinger_ja"] + i for i, s in enumerate(singers)}
    singer_map["gtsinger_ja"] = smap
    n_missing = 0
    for i, e in enumerate(meta):
        wav = os.path.join(base, str(e.get("wav_fn", "")))
        if not os.path.exists(wav):
            n_missing += 1
            continue
        ids, dur, pit, warns = gtsinger_official_item_to_arrays(e, pm)
        label_s, voiced_s = _stats_arrays(ids, dur)
        iid = f"gtsinger_ja_{i:04d}"
        ap = _save_align(c.out_dir, "gtsinger_ja", iid, ids, dur, pit, "score")
        parts = str(e.get("item_name", "")).split("#")
        singer = parts[1] if len(parts) > 1 else str(e.get("singer", ""))
        song = parts[3] if len(parts) > 3 else str(i)
        c.add_svs(id=iid, source="gtsinger_ja", audio_path=wav,
                  track_id=f"gtsinger|{singer}|{song}",
                  singer_id=smap.get(singer, SINGER_BASE["gtsinger_ja"]),
                  alignment_level=4, label_path=meta_path, align_path=ap,
                  note_source="score", presegmented=1, clean_solo=1,
                  label_s=label_s, voiced_s=voiced_s,
                  extra={"label_entry": e.get("item_name", ""),
                         "technique": parts[2] if len(parts) > 2 else "",
                         "group": parts[4] if len(parts) > 4 else ""})
    return {"missing_wav": n_missing}


def build_soulx_ms(c, root, pm, singer_map):
    md_path = os.path.join(root, "soulx-singer-jp-data/metadata/metadata_ms.json")
    adir = os.path.join(root, "_extracted/soulx-singer-jp-data/audio")
    if not (os.path.exists(md_path) and os.path.isdir(adir)):
        return {"skipped": "missing soulx ms metadata/audio"}
    md = json.load(open(md_path, "r", encoding="utf-8"))
    vids = sorted({re.sub(r"_\d+$", "", k) for k in md})
    smap = {v: SINGER_BASE["soulx_ms"] + i for i, v in enumerate(vids)}
    singer_map["soulx_ms"] = smap
    for k, e in md.items():
        wav = os.path.join(adir, k + ".wav")
        if not os.path.exists(wav):
            continue
        ids, dur, pit, warns = soulx_entry_to_arrays(e, pm)
        label_s, voiced_s = _stats_arrays(ids, dur)
        iid = f"soulxms_{_safe(k)}"
        ap = _save_align(c.out_dir, "soulx_ms", iid, ids, dur, pit, "score")
        vid = re.sub(r"_\d+$", "", k)
        c.add_svs(id=iid, source="soulx_ms", audio_path=wav,
                  track_id=f"soulx_ms|{vid}", singer_id=smap[vid],
                  alignment_level=3, label_path=md_path, align_path=ap,
                  note_source="score", clean_solo=0,
                  label_s=label_s, voiced_s=voiced_s)
    return {}


def build_jvs_music_audio_only(c, root, singer_map):
    fs = sorted(glob.glob(os.path.join(root, "_extracted/jvs_music_ver1/**/*.wav"), recursive=True))
    smap = {}
    for wav in fs:
        rel = os.path.relpath(wav, os.path.join(root, "_extracted/jvs_music_ver1"))
        parts = rel.split(os.sep)
        jvs = next((p for p in parts if re.fullmatch(r"jvs\d{3}", p)), None)
        if not jvs:
            continue
        num = int(jvs[3:])
        smap[jvs] = SINGER_BASE["jvs_music"] + num
        base = os.path.basename(wav)[:-4]
        if "song_unique" in rel:
            track = f"jvs_music|{jvs}|unique"
            role = f"unique_{base}"
            variant = int(base != "raw")
        else:
            track = f"jvs_music|{jvs}|common"
            role = f"common_{base}"
            variant = int(base != "raw")
        iid = f"jvsmusic_{jvs}_{_safe(role)}"
        c.add_audio_only(id=iid, source="jvs_music", audio_path=wav,
                         track_id=track, singer_id=smap[jvs],
                         alignment_level=0, has_lyrics=0, has_score=0,
                         variant=variant,
                         notes="无歌词/音素/音符标注，仅 Melodyne .mpd 工程")
    singer_map["jvs_music"] = smap
    return {}


def build_jacappella(c, root, pm, singer_map):
    """jaCappella：MusicXML 乐谱+歌词 + 各分轨 wav -> align npz（F0 估计每曲常数偏移）。"""
    from svs.data.jacappella_convert import build_part_arrays, estimate_score_offset
    import soundfile as sf
    base = os.path.join(root, "jaCappella")
    rows = list(csv.DictReader(open(os.path.join(base, "meta.csv"), encoding="utf-8")))
    sing_names = sorted({r.get("singer_id", "") for r in rows if r.get("singer_id", "")})
    smap = {s: SINGER_BASE["jaCappella"] + i for i, s in enumerate(sing_names)}
    singer_map["jaCappella"] = smap
    meta_key = {}
    for r in rows:
        k = (r.get("subset", ""), (r.get("title_in_en", "") or "").strip().lower(),
             r.get("voice_part", ""))
        meta_key[k] = r
    parts = ["lead_vocal", "soprano", "alto", "tenor", "bass"]
    songs = []
    for xmlp in sorted(glob.glob(os.path.join(base, "*/*/*_SVS.musicxml"))):
        songd = os.path.dirname(xmlp)
        subset = os.path.basename(os.path.dirname(songd))
        song = os.path.basename(songd)
        if not os.path.exists(os.path.join(songd, "lead_vocal.wav")):
            continue
        songs.append((subset, song, songd, xmlp))
    cache_path = os.path.join(c.out_dir, "jacappella_offsets.json")
    cache = {}
    if os.path.exists(cache_path):
        try:
            cache = json.load(open(cache_path, "r", encoding="utf-8"))
        except Exception:
            cache = {}
    n_bad = 0
    for idx, (subset, song, songd, xmlp) in enumerate(songs):
        key = f"{subset}/{song}"
        rec = cache.get(key)
        if not rec or "offset" not in rec or "match" not in rec:
            off, match, n_notes = estimate_score_offset(
                xmlp, os.path.join(songd, "lead_vocal.wav"))
            rec = {"offset": off, "match": match, "n_notes": n_notes}
            cache[key] = rec
            print(f"[jaCappella] offset {idx+1}/{len(songs)} {key}: "
                  f"off={off:.3f}s match={match:.3f} n={n_notes}", flush=True)
        off = float(rec["offset"]); match = float(rec["match"])
        wav0 = os.path.join(songd, "lead_vocal.wav")
        wd = sf.info(wav0).frames / float(sf.info(wav0).samplerate)
        if match < 0.75:
            n_bad += 1
            for part in parts:
                wav = os.path.join(songd, part + ".wav")
                if not os.path.exists(wav):
                    continue
                c.add_audio_only(
                    id=f"jacap_{subset}_{_safe(song)}_{part}",
                    source="jaCappella", audio_path=wav,
                    track_id=f"jaCappella|{subset}|{song}",
                    singer_id=smap.get(meta_key.get((subset, song.lower(), part), {})
                                       .get("singer_id", ""), SINGER_BASE["jaCappella"]),
                    alignment_level=1, has_lyrics=1, has_score=1, label_path=xmlp,
                    notes=f"偏移命中率 {match:.3f} < 0.75，未转 align")
            continue
        for part in parts:
            wav = os.path.join(songd, part + ".wav")
            if not os.path.exists(wav):
                continue
            ids, dur, pit, warns, info = build_part_arrays(xmlp, part, off, wd, pm)
            label_s, voiced_s = _stats_arrays(ids, dur)
            iid = f"jacap_{subset}_{_safe(song)}_{part}"
            ap = _save_align(c.out_dir, "jaCappella", iid, ids, dur, pit, "score")
            r = meta_key.get((subset, song.lower(), part), {})
            sing = r.get("singer_id", "")
            c.add_svs(id=iid, source="jaCappella", audio_path=wav,
                      track_id=f"jaCappella|{subset}|{song}",
                      singer_id=smap.get(sing, SINGER_BASE["jaCappella"]),
                      alignment_level=3, label_path=xmlp, align_path=ap,
                      note_source="score", clean_solo=1,
                      label_s=label_s, voiced_s=voiced_s,
                      extra={"annotation_confidence": round(match, 4),
                             "offset_sec": round(off, 3),
                             "lyrics_source": "SVS.musicxml",
                             "score_notes": int(info.get("n_notes", 0))})
    with open(cache_path, "w", encoding="utf-8") as fh:
        json.dump(cache, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return {"songs": len(songs), "low_match_songs": n_bad}


def build_jvnv_speech(c, root, singer_map):
    base = glob.glob(os.path.join(root, "_extracted/jvnv/**"), recursive=True)
    wavs = sorted(glob.glob(os.path.join(root, "_extracted/jvnv/**/*.wav"), recursive=True))
    if not wavs:
        return {"skipped": "missing jvnv"}
    # 找到 transcription.csv 与 nv_label 目录
    tpath = None
    nv_root = None
    for p in glob.glob(os.path.join(root, "_extracted/jvnv/**"), recursive=True):
        if os.path.isfile(p) and os.path.basename(p) == "transcription.csv":
            tpath = p
        if os.path.isdir(p) and os.path.basename(p) == "nv_label":
            nv_root = p
    trans = {}
    if tpath:
        for line in open(tpath, encoding="utf-8", errors="ignore"):
            parts = line.rstrip("\n").split("|")
            if len(parts) >= 2 and parts[0] and not parts[0].startswith("id"):
                trans[parts[0]] = "|".join(parts[1:]).strip()
    speakers = sorted({os.path.basename(w)[:2] for w in wavs})
    smap = {s: SINGER_BASE["jvnv"] + i for i, s in enumerate(speakers)}
    singer_map["jvnv"] = smap
    n = 0
    for wav in wavs:
        stem = os.path.splitext(os.path.basename(wav))[0]
        if "_" not in stem or not re.match(r"^[FM]\d_", stem):
            continue
        speaker = stem[:2]
        rest = stem[3:]  # emotion_session_id
        text = trans.get(rest, "")
        nv = None
        if nv_root:
            cand = os.path.join(nv_root, speaker, stem + ".txt")
            if os.path.exists(cand):
                nv = os.path.abspath(cand)
        iid = f"jvnv_{_safe(stem)}"
        c.add_speech(id=iid, source="jvnv", audio_path=wav, speaker=speaker,
                     text=text, nv_label=nv)
        n += 1
    return {"items": n}


def _raw_scan(glob_pat):
    fs = glob.glob(glob_pat, recursive=True)
    with ThreadPoolExecutor(16) as ex:
        ds = list(ex.map(_wav_dur, fs))
    return len(fs), sum(ds) / 3600.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default=os.path.join(ROOT, "datasets"))
    ap.add_argument("--out", default=os.path.join(ROOT, "datasets", "_converted"))
    args = ap.parse_args()
    root = os.path.abspath(args.datasets)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    # ja-singing-phoneme-annotated 自 2026-12-19 起被明确排除，不保留旧 align 残留
    stale = os.path.join(out, "align", "ja_singing_phoneme")
    if os.path.isdir(stale):
        import shutil
        shutil.rmtree(stale)
    pm = load_phone_map()
    c = Collector(out)
    singer_map = {}

    build_kiritan(c, root, pm, singer_map)
    build_namine(c, root, pm, singer_map)
    build_oniku(c, root, pm, singer_map)
    build_jsut(c, root, pm, singer_map)
    build_pjs(c, root, pm, singer_map)
    build_gtsinger_ja(c, root, pm, singer_map)
    build_soulx_ms(c, root, pm, singer_map)
    build_jvs_music_audio_only(c, root, singer_map)
    build_jacappella(c, root, pm, singer_map)
    build_jvnv_speech(c, root, singer_map)

    # 写 manifest jsonl（排序稳定）
    c.manifest.sort(key=lambda x: (x["source"], x["id"]))
    c.audio_only.sort(key=lambda x: (x["source"], x["id"]))
    c.speech.sort(key=lambda x: (x["source"], x["id"]))
    for name, rows in [("manifest.jsonl", c.manifest),
                       ("manifest_audio_only.jsonl", c.audio_only),
                       ("manifest_speech.jsonl", c.speech)]:
        with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(os.path.join(out, "singer_map.json"), "w", encoding="utf-8") as fh:
        json.dump(singer_map, fh, ensure_ascii=False, indent=2, sort_keys=True)

    # 原始音频盘点（按仓库）
    raw_globs = {
        "kiritan": os.path.join(root, "_extracted/kiritan_singing/**/*.wav"),
        "namine": os.path.join(root, "_extracted/namine-ritsu-singing-db/**/*.wav"),
        "oniku": os.path.join(root, "_extracted/oniku-kurumi-utagoe-db/**/*.wav"),
        "jsut_song": os.path.join(root, "_extracted/jsut-song/**/*.wav"),
        "pjs": os.path.join(root, "_extracted/PJS_corpus_ver1.1/**/*.wav"),
        "gtsinger_ja": os.path.join(root, "GTSinger/Japanese/**/*.wav"),
        "soulx_singer_jp": os.path.join(root, "_extracted/soulx-singer-jp-data/audio/*.wav"),
        "jvs_music": os.path.join(root, "_extracted/jvs_music_ver1/**/*.wav"),
        "jvnv": os.path.join(root, "_extracted/jvnv/**/*.wav"),
        "jaCappella": os.path.join(root, "jaCappella/*/*/*.wav"),
    }
    raw = {k: _raw_scan(v) for k, v in raw_globs.items()}

    # inventory
    inv = {"sources": {}, "raw_audio": {}, "totals": {}}
    for s, st in sorted(c.stats.items()):
        inv["sources"][s] = {
            "items": st["items"],
            "unique_tracks": len(st["unique_tracks"]),
            "wav_hours": round(st["wav_hours"], 4),
            "label_hours": round(st["label_hours"], 4),
            "voiced_hours": round(st["voiced_hours"], 4),
            "unique_track_voiced_hours": round(sum(st["track_voiced"].values()) / 3600.0, 4),
            "notes": sorted(st["notes"]),
        }
    for k, (n, h) in raw.items():
        inv["raw_audio"][k] = {"files": n, "hours": round(h, 4)}

    # 训练可用汇总（精标/对齐 vs 弱/未对齐）
    def _hours(rows, key):
        return round(sum(r[key] for r in rows) / 3600.0, 4)

    gold = [r for r in c.manifest if r["alignment_level"] >= 3 and not r["duplicate"]]
    gold_noaug = [r for r in gold if not r["is_augmentation"]]
    weak = [r for r in c.manifest if r["alignment_level"] < 3]
    # 独立曲目（同 track 仅计一次）有声时长：非重复项中按 track 取最大值
    track_best = {}
    for r in c.manifest:
        if r["duplicate"]:
            continue
        track_best[r["track_id"]] = max(track_best.get(r["track_id"], 0.0), r["voiced_sec"])
    inv["totals"] = {
        "svs_manifest_items": len(c.manifest),
        "svs_manifest_items_nondup": len([r for r in c.manifest if not r["duplicate"]]),
        "converted_label_hours": _hours(c.manifest, "label_sec"),
        "converted_voiced_hours": _hours(c.manifest, "voiced_sec"),
        "converted_wav_hours": _hours(c.manifest, "duration_sec"),
        "gold_items": len(gold),
        "gold_label_hours": _hours(gold, "label_sec"),
        "gold_voiced_hours": _hours(gold, "voiced_sec"),
        "gold_wav_hours": _hours(gold, "duration_sec"),
        "gold_manifest_items_noaug": len(gold_noaug),
        "gold_noaug_label_hours": _hours(gold_noaug, "label_sec"),
        "gold_noaug_voiced_hours": _hours(gold_noaug, "voiced_sec"),
        "gold_track_max_voiced_hours": round(sum(track_best.values()) / 3600.0, 4),
        "weak_items": len(weak),
        "weak_label_hours": _hours(weak, "label_sec"),
        "weak_voiced_hours": _hours(weak, "voiced_sec"),
        "weak_wav_hours": _hours(weak, "duration_sec"),
        "audio_only_items": len(c.audio_only),
        "audio_only_hours": _hours(c.audio_only, "duration_sec"),
        "speech_items": len(c.speech),
        "speech_hours": _hours(c.speech, "duration_sec"),
    }
    # 另加每个 source 的 label/voiced 合计（在 sources 里已有 label/voiced）
    inv["links"] = REPO_LINKS
    inv["excluded_datasets"] = [
        {"dataset": "ja-singing-phoneme-annotated",
         "link": REPO_LINKS["ja-singing-phoneme-annotated"],
         "reason": "user rule 2026-12-19: 不能算入训练数据，已从 manifest/inventory 统计排除"},
    ]
    with open(os.path.join(out, "inventory.json"), "w", encoding="utf-8") as fh:
        json.dump(inv, fh, ensure_ascii=False, indent=2, sort_keys=True)

    print(f"[unified] manifest={len(c.manifest)} audio_only={len(c.audio_only)} speech={len(c.speech)}")
    for s, st in sorted(c.stats.items()):
        print(f"  {s:16s} items={st['items']:4d} label_h={st['label_hours']:6.3f} "
              f"voiced_h={st['voiced_hours']:6.3f} tracks={len(st['unique_tracks'])}")
    print("[unified] raw_audio:", {k: (v[0], round(v[1], 3)) for k, v in raw.items()})
    print("[unified] totals:", inv["totals"])
    print(f"[unified] -> {out}")


if __name__ == "__main__":
    main()
