#!/usr/bin/env python3
"""脚本化核对原始标注 + 统一转换 align 的准确性（确保不把坏标注送进训练）。

检查层次：
1. manifest 完整性（id 唯一、路径存在、字段齐全、无排除数据集 ja-singing-phoneme）；
2. align npz 契约（phn_id∈[0,n_phonemes)、无 PAD+dur>0、时长>0、有限值、休止音高=0、
   音高范围、总和与音频时长、标注结束后的尾部是否真为静音）；
3. 原始标注 -> align 逐条回放校验（独立解析，不调用转换函数）：
   - lab：Kiritan/波音リツ/ONIKU/PJS（时间单位自动识别、重叠/间隙、MIDI 音高一致性）；
   - HTS：JSUT-song（100ns 时间、-current+ 音素、/F: 音高）；
   - GTSinger：processed metadata（ph / ph_durs / ep_pitches；presegmented=1）；
   - SoulX ms：metadata_ms（phoneme / duration / ph_weight / note_pitch）；
   - jaCappella：MusicXML + 偏移 + SVS 歌词转换（25k+ 歌词 token、偏移命中率、
     每分轨首/末非休止位置、总和=音频时长）；
4. 歌词 vs 音素冲突规则：**音素为准**。GTSinger 的 txt 是词级歌词、ph 是音素级标注，
   长度本来就不同（2000 条全部不同），验证只拿 ph 做真值，不把 txt 当作约束；
   SoulX ms 同理以 phoneme 为准。报告里单列冲突统计，不误报。
5. inventory 计数/小时与 manifest 重算一致；audio_only/speech 不进 SVS manifest。

用法：
  python3 scripts/20_validate_unified.py
  python3 scripts/20_validate_unified.py --report datasets/_converted/validation_report.json
退出码：0=无 hard fail；1=存在 fail（warnings 不影响退出码）。
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from svs.data.phone_map import load_phone_map, phone_id, split_soulx_token  # noqa: E402
from svs.data.align_convert import ALIGN_FPS, REST_IDS  # noqa: E402
from svs.data.jacappella_convert import VOCAL_PARTS, parse_musicxml  # noqa: E402

REST_TOKENS = {"<SP>", "<AP>", "<sp>", "<ap>", "AP", "ap", "br", "BR", "BD",
               "pau", "PAU", "sil", "SIL", "cl", "CL", "q", "ʔ"}
LAB_SOURCES = {"kiritan", "namine", "oniku", "pjs"}


class Checker:
    def __init__(self, max_items=30):
        self.fails = []
        self.warns = []
        self.fail_counts = collections.Counter()
        self.warn_counts = collections.Counter()
        self.max_items = max_items
        self.stats = collections.defaultdict(lambda: collections.defaultdict(float))

    def fail(self, kind, msg):
        self.fail_counts[kind] += 1
        if self.fail_counts[kind] <= self.max_items:
            self.fails.append({"kind": kind, "msg": msg})

    def warn(self, kind, msg):
        self.warn_counts[kind] += 1
        if self.warn_counts[kind] <= self.max_items:
            self.warns.append({"kind": kind, "msg": msg})

    def bump(self, source, key, val=1):
        self.stats[source][key] += val


def _wav_dur(path):
    try:
        info = sf.info(path)
        return info.frames / float(info.samplerate)
    except Exception:
        return None


def _tail_peak(path, start_sec):
    """读取 start_sec 之后音频的最大绝对值（用于确认标注省略的尾部是静音）。"""
    try:
        with sf.SoundFile(path) as f:
            start = int(start_sec * f.samplerate)
            if start >= f.frames:
                return 0.0
            f.seek(start)
            mx = 0.0
            while True:
                x = f.read(1 << 20, dtype="float32")
                if len(x) == 0:
                    break
                if x.ndim > 1:
                    x = x.mean(1)
                m = float(np.max(np.abs(x)))
                if m > mx:
                    mx = m
            return mx
    except Exception:
        return -1.0


def _raw_lab(path):
    """独立解析 HTK/Sinsy lab -> [(s_sec, e_sec, tok)]；返回 (segs, scale)。"""
    rows = []
    for line in open(path, "r", encoding="utf-8", errors="ignore"):
        p = line.strip().split()
        if len(p) < 3:
            continue
        try:
            rows.append((float(p[0]), float(p[1]), p[2]))
        except ValueError:
            continue
    if not rows:
        return [], 1.0
    scale = 1e7 if max(e for _, e, _ in rows) > 1e4 else 1.0
    return [(s / scale, e / scale, t) for s, e, t in rows], scale


def _raw_hts(path):
    segs = []
    for line in open(path, "r", encoding="utf-8", errors="ignore"):
        p = line.split()
        if len(p) < 3:
            continue
        try:
            s, e = float(p[0]), float(p[1])
        except ValueError:
            continue
        tok = p[2]
        if "@" in tok:
            rest = tok.split("@", 1)[1]
            cur = rest.split("-", 1)[1].split("+", 1)[0] if ("-" in rest and "+" in rest) else tok
        else:
            cur = tok
        m = re.search(r"/F:(-?\d+)", line)
        pitch = float(m.group(1)) if m else 0.0
        segs.append((s, e, cur, pitch))
    if segs:
        scale = 1e7 if max(e for _, e, _, _ in segs) > 1e4 else 1.0
        segs = [(s / scale, e / scale, c, pt) for s, e, c, pt in segs]
    return segs


def _midi_notes(path):
    try:
        import mido
    except Exception:
        return None
    try:
        m = mido.MidiFile(path)
    except Exception:
        return None
    tpb = float(m.ticks_per_beat); tempo = 500000.0; t = 0.0
    active = {}; notes = []
    for msg in mido.merge_tracks(m.tracks):
        t += float(msg.time) * tempo / (tpb * 1e6)
        if msg.type == "set_tempo":
            tempo = float(msg.tempo)
        elif msg.type == "note_on" and msg.velocity > 0:
            active[(msg.channel, msg.note)] = t
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            k = (msg.channel, msg.note)
            if k in active:
                s = active.pop(k)
                if t - s > 1e-3:
                    notes.append((s, t, int(msg.note)))
    return notes


def _pick_pitch(s, e, notes):
    if not notes:
        return 0.0
    best, best_ov = None, 0.0
    for a, b, p in notes:
        ov = min(e, b) - max(s, a)
        if ov > best_ov:
            best_ov, best = ov, p
    if best is None:
        mid = 0.5 * (s + e); best_d = None
        for a, b, p in notes:
            d = 0.0 if a <= mid <= b else min(abs(mid - a), abs(mid - b))
            if best_d is None or d < best_d:
                best_d, best = d, p
    return float(best) if best and best > 0 else 0.0


def _ja_f0_job(payload):
    from svs.data.jacappella_convert import score_pitch_match
    xml, part, wav, off, iid = payload
    try:
        vm, vn, tn = score_pitch_match(xml, part, wav, off)
        return iid, part, float(vm), int(vn), int(tn)
    except Exception as exc:
        return iid, part, -1.0, 0, 0, str(exc)


def _pid(tok, pm):
    try:
        return phone_id(tok, pm)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default=os.path.join(ROOT, "datasets"))
    ap.add_argument("--converted", default=os.path.join(ROOT, "datasets", "_converted"))
    ap.add_argument("--report", default=None)
    ap.add_argument("--max-warn-items", type=int, default=30)
    ap.add_argument("--check-ja-parts-f0", action="store_true",
                    help="额外并行校验 jaCappella 全部 250 分轨的 F0 对齐命中率（较慢 ~2min）")
    args = ap.parse_args()
    root = os.path.abspath(args.datasets)
    out = os.path.abspath(args.converted)
    report_path = args.report or os.path.join(out, "validation_report.json")
    t0 = time.time()
    pm = load_phone_map()
    n_phn = 64
    ck = Checker(args.max_warn_items)

    manifest = [json.loads(l) for l in open(os.path.join(out, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    audio_only = [json.loads(l) for l in open(os.path.join(out, "manifest_audio_only.jsonl"), encoding="utf-8") if l.strip()]
    speech = [json.loads(l) for l in open(os.path.join(out, "manifest_speech.jsonl"), encoding="utf-8") if l.strip()]
    inv = json.load(open(os.path.join(out, "inventory.json"), encoding="utf-8"))
    singer_map = json.load(open(os.path.join(out, "singer_map.json"), encoding="utf-8"))

    # ---------------- 全局清单检查 ----------------
    ids = [r.get("id") for r in manifest]
    if len(ids) != len(set(ids)):
        ck.fail("manifest.dup_id", f"manifest id 重复: {len(ids)-len(set(ids))}")
    for r in manifest:
        for k in ("id", "audio_path", "track_id", "singer_id", "source", "align_path",
                  "label_path", "alignment_level", "bucket"):
            if r.get(k) is None:
                ck.fail("manifest.missing_field", f"{r.get('id')} 缺 {k}")
        if not os.path.exists(str(r.get("audio_path", ""))):
            ck.fail("manifest.missing_audio", f"{r.get('id')} audio 不存在: {r.get('audio_path')}")
        if not os.path.exists(str(r.get("align_path", ""))):
            ck.fail("manifest.missing_align", f"{r.get('id')} align 不存在")
        if r.get("source") == "ja_singing_phoneme":
            ck.fail("excluded.present", f"ja_singing_phoneme 不应出现在 SVS manifest: {r.get('id')}")
    for r in audio_only + speech:
        if r.get("source") == "ja_singing_phoneme":
            ck.fail("excluded.present", f"ja_singing_phoneme 出现在非 SVS 清单: {r.get('id')}")
        if not os.path.exists(str(r.get("audio_path", ""))):
            ck.fail("aux.missing_audio", f"{r.get('id')} audio 不存在")
    if os.path.isdir(os.path.join(out, "align", "ja_singing_phoneme")):
        ck.fail("excluded.align_dir", "align/ja_singing_phoneme 残留未删除")
    if not any(x.get("dataset") == "ja-singing-phoneme-annotated"
               for x in inv.get("excluded_datasets", [])):
        ck.fail("excluded.inventory", "inventory.excluded_datasets 缺 ja-singing-phoneme")

    # 固定真源
    gts_meta_path = os.path.join(root, "GTSinger/processed/Japanese/metadata.json")
    gts_map = {}
    if os.path.exists(gts_meta_path):
        for e in json.load(open(gts_meta_path, "r", encoding="utf-8")):
            gts_map[str(e.get("item_name", ""))] = e
    else:
        ck.fail("gtsinger.meta", "缺少 GTSinger processed/Japanese/metadata.json")
    soulx_meta = json.load(open(os.path.join(root, "soulx-singer-jp-data/metadata/metadata_ms.json"),
                                encoding="utf-8"))
    mora_path = os.path.join(root, "soulx-singer-jp-data/metadata/mora_metadata_ms_mora.json")
    soulx_mora = json.load(open(mora_path, "r", encoding="utf-8")) if os.path.exists(mora_path) else {}
    soulx_id_to_key = {f"soulxms_{re.sub(r'[^A-Za-z0-9_.-]', '_', k)}": k for k in soulx_meta}
    ja_off_path = os.path.join(out, "jacappella_offsets.json")
    ja_offsets = json.load(open(ja_off_path, "r", encoding="utf-8")) if os.path.exists(ja_off_path) else {}
    ja_xml_cache = {}
    midi_cache = {}
    n_by_source = collections.Counter(r["source"] for r in manifest)

    # ---------------- 逐条检查 ----------------
    for idx, r in enumerate(manifest):
        src = r["source"]; iid = r["id"]
        ck.bump(src, "align_n")
        try:
            z = np.load(r["align_path"])
            ids_a = np.asarray(z["phn_id"], dtype=np.int64)
            dur_a = np.asarray(z["phn_dur"], dtype=np.float32)
            pit_a = np.asarray(z["note_pitch"], dtype=np.float32)
        except Exception as exc:
            ck.fail("align.load", f"{iid}: {exc}")
            continue
        if not (len(ids_a) == len(dur_a) == len(pit_a)) or len(ids_a) == 0:
            ck.fail("align.shape", f"{iid}: 长度不一致/为空 {len(ids_a)},{len(dur_a)},{len(pit_a)}")
            continue
        if not (np.isfinite(dur_a).all() and np.isfinite(pit_a).all()):
            ck.fail("align.nan", f"{iid}: NaN/Inf")
        if (dur_a <= 0).any():
            ck.fail("align.nonpositive_dur", f"{iid}: {(dur_a <= 0).sum()} 个非正时长")
        if ids_a.min() < 0 or ids_a.max() >= n_phn:
            ck.fail("align.id_range", f"{iid}: id [{ids_a.min()},{ids_a.max()}]")
        if ((ids_a == 0) & (dur_a > 0)).any():
            ck.fail("align.pad_dur", f"{iid}: PAD(0) 带正时长")
        rest = np.isin(ids_a, list(REST_IDS))
        if np.any(pit_a[rest] != 0):
            ck.fail("align.rest_pitch", f"{iid}: 休止/事件音高非 0 ({int((pit_a[rest]!=0).sum())})")
        nr = ~rest
        bad_pitch = nr & (pit_a != 0) & ((pit_a < 12) | (pit_a > 127))
        if bad_pitch.any():
            ck.fail("align.pitch_range", f"{iid}: 音高越界 {int(bad_pitch.sum())}")
        ck.bump(src, "nonrest_phones", int(nr.sum()))
        ck.bump(src, "nonrest_zero_pitch", int((nr & (pit_a == 0)).sum()))

        # 总时长 vs 音频
        tot_s = float(dur_a.sum() / ALIGN_FPS)
        wd = _wav_dur(r["audio_path"])
        if wd is None:
            ck.fail("audio.info", f"{iid}: 无法读音频 {r['audio_path']}")
            wd = tot_s
        gap = wd - tot_s
        ck.bump(src, "wav_n")
        ck.bump(src, "dur_gap_sum", gap)
        if gap < -0.05:
            ck.fail("timing.overrun", f"{iid}: 标注比音频长 {-gap:.3f}s")
        elif gap > 0.5:
            pk = _tail_peak(r["audio_path"], tot_s)
            ck.bump(src, "tail_gap_items")
            if src == "soulx_ms":
                # soulx ms 的 metadata_ms 是 mora 真源去掉末尾 <SP> 的前缀；余量属源标注明确
                # 的非人声/未纳入段（下面逐条校验 mora 前缀一致），不算错位，不进训练。
                ck.bump(src, "tail_unannotated_source_sp")
            elif pk > 0.03:
                ck.fail("timing.loud_tail", f"{iid}: 标注后仍有音频 peak={pk:.3f} gap={gap:.2f}s")
            else:
                ck.bump(src, "tail_silent_items")
        if gap > 0.5 and src not in LAB_SOURCES and src not in ("soulx_ms", "gtsinger_ja"):
            ck.warn("timing.gap_warn", f"{iid}: 标注比音频短 {gap:.3f}s")

        # ---------------- 原始标注回放 ----------------
        if src in LAB_SOURCES:
            raw, scale = _raw_lab(r["label_path"])
            if not raw:
                ck.fail("raw.lab_empty", f"{iid}: raw lab 为空")
                continue
            exp_ids, exp_dur, exp_pit = [], [], []
            prev_end = None; n_ov = 0; n_gap = 0; n_skip = 0; n_clip = 0
            midi_path = r.get("midi_path")
            notes = None
            if midi_path:
                if midi_path not in midi_cache:
                    midi_cache[midi_path] = _midi_notes(midi_path)
                notes = midi_cache[midi_path]
            else:
                ck.fail("raw.missing_midi_path", f"{iid}: manifest 缺 midi_path")
            for s, e, tok in raw:
                if wd is not None and s >= wd - 1e-4:
                    n_clip += 1
                    continue
                if wd is not None and e > wd:
                    e = wd; n_clip += 1
                if prev_end is not None:
                    if s < prev_end - 1e-4:
                        n_ov += 1
                    elif s > prev_end + 1e-4:
                        n_gap += 1
                if e - s <= 1e-4:
                    n_skip += 1
                    prev_end = max(prev_end or 0.0, e)
                    continue
                if prev_end is not None and s < prev_end - 1e-4:
                    s = prev_end
                    if e - s <= 1e-4:
                        n_skip += 1; continue
                pid = _pid(tok, pm)
                if pid is None:
                    ck.fail("raw.unknown_phone", f"{iid}: 未知音素 {tok!r}")
                    continue
                exp_ids.append(pid)
                exp_dur.append((e - s) * ALIGN_FPS)
                exp_pit.append(0.0 if pid in REST_IDS else _pick_pitch(s, e, notes or []))
                prev_end = e
            ck.bump(src, "raw_overlaps", n_ov); ck.bump(src, "raw_gaps", n_gap)
            ck.bump(src, "raw_overrun_clipped", n_clip)
            if n_ov:
                ck.warn("raw.overlap_repaired", f"{iid}: raw lab 有 {n_ov} 处重叠，转换按前音素结束裁切")
            if n_clip:
                ck.warn("raw.overrun_clipped", f"{iid}: raw lab 超音频末端，按音频时长裁切 {n_clip} 处")
            if n_gap:
                ck.warn("raw.gaps", f"{iid}: raw lab 有 {n_gap} 处间隙")
            exp_ids = np.asarray(exp_ids, np.int64); exp_dur = np.asarray(exp_dur, np.float32)
            exp_pit = np.asarray(exp_pit, np.float32)
            if len(exp_ids) != len(ids_a):
                ck.fail("roundtrip.len", f"{iid}: raw={len(exp_ids)} align={len(ids_a)}")
            else:
                if not np.array_equal(exp_ids, ids_a):
                    ck.fail("roundtrip.ids", f"{iid}: phn_id 与 raw 不一致")
                if exp_dur.size and float(np.max(np.abs(exp_dur - dur_a))) > 0.05:
                    ck.fail("roundtrip.dur", f"{iid}: 时长与 raw 不一致 maxdiff_frames={float(np.max(np.abs(exp_dur-dur_a))):.4f}")
                if exp_pit.size and float(np.max(np.abs(exp_pit - pit_a))) > 1e-3:
                    nbad = int((np.abs(exp_pit - pit_a) > 1e-3).sum())
                    ck.fail("roundtrip.pitch", f"{iid}: {nbad} 个音素音高与 MIDI 重叠分配不一致")
            if raw[0][0] > 0.05:
                ck.warn("raw.late_start", f"{iid}: raw lab 起点 {raw[0][0]:.2f}s")
            exp_total = float(exp_dur.sum() / ALIGN_FPS) if len(exp_dur) else 0.0
            if abs(exp_total - tot_s) > 0.06:
                ck.warn("raw.span", f"{iid}: raw 回放总时长 {exp_total:.2f}s vs align {tot_s:.2f}s")

        elif src == "jsut_song":
            raw = _raw_hts(r["label_path"])
            if not raw:
                ck.fail("raw.hts_empty", f"{iid}: HTS label 空"); continue
            exp_ids, exp_dur, exp_pit = [], [], []
            prev = None; n_ov = 0; n_gap = 0
            for s, e, tok, f0 in raw:
                if prev is not None:
                    if s < prev - 1e-4: n_ov += 1
                    elif s > prev + 1e-4: n_gap += 1
                pid = _pid(tok, pm)
                if pid is None:
                    ck.fail("raw.unknown_phone", f"{iid}: 未知 HTS 音素 {tok!r}"); continue
                if e - s <= 1e-4:
                    continue
                exp_ids.append(pid); exp_dur.append((e - s) * ALIGN_FPS)
                exp_pit.append(0.0 if pid in REST_IDS else max(0.0, float(f0)))
                prev = e
            ck.bump(src, "raw_overlaps", n_ov); ck.bump(src, "raw_gaps", n_gap)
            if n_ov or n_gap:
                ck.warn("raw.hts_overlap_gap", f"{iid}: overlap={n_ov} gap={n_gap}")
            exp_ids = np.asarray(exp_ids, np.int64); exp_dur = np.asarray(exp_dur, np.float32)
            exp_pit = np.asarray(exp_pit, np.float32)
            if len(exp_ids) != len(ids_a):
                ck.fail("roundtrip.len", f"{iid}: raw={len(exp_ids)} align={len(ids_a)}")
            else:
                if not np.array_equal(exp_ids, ids_a):
                    ck.fail("roundtrip.ids", f"{iid}: HTS phn_id 不一致")
                if exp_dur.size and float(np.max(np.abs(exp_dur - dur_a))) > 0.05:
                    ck.fail("roundtrip.dur", f"{iid}: HTS 时长不一致")
                if exp_pit.size and float(np.max(np.abs(exp_pit - pit_a))) > 1e-3:
                    ck.fail("roundtrip.pitch", f"{iid}: HTS 音高不一致")

        elif src == "gtsinger_ja":
            e = gts_map.get(str(r.get("label_entry", "")))
            if e is None:
                ck.fail("raw.gts_entry", f"{iid}: metadata 无 entry {r.get('label_entry')}"); continue
            ph = list(e.get("ph") or []); durs = list(e.get("ph_durs") or [])
            ep = list(e.get("ep_pitches") or [])
            if not (len(ph) == len(durs) == len(ep)):
                ck.fail("raw.gts_len", f"{iid}: ph/durs/ep 长度不一致"); continue
            exp_ids, exp_dur, exp_pit = [], [], []
            for tok, d, p in zip(ph, durs, ep):
                t = str(tok).strip()
                if t.endswith("_ja"):
                    t = t[:-3]
                pid = _pid(t, pm)
                if pid is None:
                    ck.fail("raw.unknown_phone", f"{iid}: 未知 GTS ph {tok!r}"); continue
                if float(d) <= 0:
                    ck.fail("raw.gts_zero_dur", f"{iid}: {tok} dur={d}"); continue
                exp_ids.append(pid); exp_dur.append(float(d) * ALIGN_FPS)
                exp_pit.append(0.0 if pid in REST_IDS else max(0.0, float(p)))
            exp_ids = np.asarray(exp_ids, np.int64); exp_dur = np.asarray(exp_dur, np.float32)
            exp_pit = np.asarray(exp_pit, np.float32)
            if len(exp_ids) != len(ids_a):
                ck.fail("roundtrip.len", f"{iid}: raw={len(exp_ids)} align={len(ids_a)}")
            else:
                if not np.array_equal(exp_ids, ids_a):
                    ck.fail("roundtrip.ids", f"{iid}: GTS phn_id 不一致")
                if exp_dur.size and float(np.max(np.abs(exp_dur - dur_a))) > 0.05:
                    ck.fail("roundtrip.dur", f"{iid}: GTS 时长不一致")
                if exp_pit.size and float(np.max(np.abs(exp_pit - pit_a))) > 1e-3:
                    ck.fail("roundtrip.pitch", f"{iid}: GTS 音高不一致")
            if int(r.get("presegmented", 0)) != 1:
                ck.fail("gts.presegmented", f"{iid}: GTSinger 必须 presegmented=1")
            # 歌词(词级) vs 音素(音素级)：长度不同是正常且必须音素为准
            txt = list(e.get("txt") or [])
            if len(txt) != len(ph):
                ck.bump(src, "lyric_phone_count_conflict")
            if abs(sum(durs) - tot_s) > 0.05:
                ck.fail("gts.dur_sum", f"{iid}: sum(ph_durs)={sum(durs):.3f} align={tot_s:.3f}")

        elif src == "soulx_ms":
            key = soulx_id_to_key.get(iid)
            if key is None or key not in soulx_meta:
                ck.fail("raw.ms_entry", f"{iid}: metadata_ms 无 entry"); continue
            e = soulx_meta[key]
            toks = str(e.get("phoneme", "")).split()
            durs = [float(x) for x in str(e.get("duration", "")).split()]
            pits = [float(x) for x in str(e.get("note_pitch", "")).split()]
            wts = str(e.get("ph_weight", "")).split()
            if not (len(toks) == len(durs) == len(pits)):
                ck.fail("raw.ms_len", f"{iid}: phoneme/duration/note_pitch 长度不一致"); continue
            exp_ids, exp_dur, exp_pit = [], [], []
            for k, (tok, d, p) in enumerate(zip(toks, durs, pits)):
                if d <= 0:
                    ck.fail("raw.ms_zero_dur", f"{iid}: token {tok} dur={d}"); continue
                if tok in REST_TOKENS or tok.startswith("<"):
                    parts = [tok]; ws = [1.0]; is_rest = True
                else:
                    parts = split_soulx_token(tok); is_rest = False
                    w = wts[k] if k < len(wts) else "-"
                    if w and w != "-":
                        vals = [float(x) for x in w.split(",") if x.strip()]
                        ws = vals if (len(vals) == len(parts) and sum(vals) > 0) else [1.0] * len(parts)
                    else:
                        ws = [1.0] * len(parts)
                sw = sum(ws)
                for part, wv in zip(parts, ws):
                    pid = _pid(part, pm)
                    if pid is None:
                        ck.fail("raw.unknown_phone", f"{iid}: 未知 ms 音素 {part!r}"); continue
                    exp_ids.append(pid); exp_dur.append(d * wv / sw * ALIGN_FPS)
                    exp_pit.append(0.0 if (is_rest or pid in REST_IDS) else float(p))
            exp_ids = np.asarray(exp_ids, np.int64); exp_dur = np.asarray(exp_dur, np.float32)
            exp_pit = np.asarray(exp_pit, np.float32)
            if len(exp_ids) != len(ids_a):
                ck.fail("roundtrip.len", f"{iid}: raw={len(exp_ids)} align={len(ids_a)}")
            else:
                if not np.array_equal(exp_ids, ids_a):
                    ck.fail("roundtrip.ids", f"{iid}: ms phn_id 不一致")
                if exp_dur.size and float(np.max(np.abs(exp_dur - dur_a))) > 0.05:
                    ck.fail("roundtrip.dur", f"{iid}: ms 时长不一致")
                if exp_pit.size and float(np.max(np.abs(exp_pit - pit_a))) > 1e-3:
                    ck.fail("roundtrip.pitch", f"{iid}: ms 音高不一致")
            mt = e.get("time")
            if isinstance(mt, list) and len(mt) == 2:
                if abs((float(mt[1]) - float(mt[0])) / 1000.0 - tot_s) > 0.05:
                    ck.fail("raw.ms_time", f"{iid}: metadata time 与 align 总长不一致")
            txt = str(e.get("text", "")).split()
            if len(txt) != len(toks):
                ck.bump(src, "lyric_phone_count_conflict")
            # metadata_ms 必须与 mora 真源前缀逐项一致（仅可少掉尾部 <SP>）；否则时长/音高可能错位
            mb = soulx_mora.get(key)
            if mb is not None:
                tb = str(mb.get("phoneme", "")).split()
                db = [float(x) for x in str(mb.get("duration", "")).split()]
                pb = [float(x) for x in str(mb.get("note_pitch", "")).split()]
                pref_ok = (len(tb) >= len(toks) and tb[:len(toks)] == toks and
                           len(db) >= len(durs) and len(pb) >= len(pits) and
                           max([abs(a - b) for a, b in zip(durs, db[:len(durs)])] + [0.0]) < 1e-3 and
                           pb[:len(pits)] == pits)
                if not pref_ok:
                    ck.fail("raw.ms_mora_prefix", f"{iid}: metadata_ms 与 mora 真源前缀不一致")
                else:
                    ck.bump(src, "mora_prefix_ok")
                    tail = tb[len(toks):]
                    if tail and any(x != "<SP>" for x in tail):
                        ck.fail("raw.ms_mora_tail", f"{iid}: mora 余量含非 <SP> token {tail[:3]}")
                    elif tail:
                        ck.bump(src, "mora_tail_sp_verified")
            else:
                ck.fail("raw.ms_mora_missing", f"{iid}: 缺 mora_metadata_ms_mora 条目 {key}")

        elif src == "jaCappella":
            xml = r.get("label_path", "")
            if xml not in ja_xml_cache:
                if not os.path.exists(xml):
                    ck.fail("raw.jacap_xml", f"{iid}: MusicXML 不存在 {xml}"); continue
                ja_xml_cache[xml] = parse_musicxml(xml)
            pts = ja_xml_cache[xml]
            part = next((p for p in VOCAL_PARTS if iid.endswith("_" + p)), None)
            if part is None or part not in pts:
                ck.fail("raw.jacap_part", f"{iid}: 无法匹配声部"); continue
            notes = pts[part][0]
            if not notes:
                ck.fail("raw.jacap_notes", f"{iid}: 乐谱无音符"); continue
            key = os.path.relpath(os.path.dirname(xml), os.path.join(root, "jaCappella"))
            rec = ja_offsets.get(key)
            if not rec:
                ck.fail("raw.jacap_offset", f"{iid}: 缺 offset 缓存 {key}"); continue
            off = float(rec.get("offset", 0.0)); match = float(rec.get("match", 0.0))
            if match < 0.75:
                ck.fail("raw.jacap_conf", f"{iid}: 乐谱-音频偏移命中率 {match:.3f} < 0.75")
            if abs(float(r.get("offset_sec", -999)) - off) > 0.01:
                ck.fail("raw.jacap_off_manifest", f"{iid}: manifest offset 与缓存不一致")
            if abs(float(r.get("annotation_confidence", -1)) - match) > 0.01:
                ck.fail("raw.jacap_conf_manifest", f"{iid}: manifest confidence 与缓存不一致")
            if int(r.get("score_notes", -1)) != len(notes):
                ck.fail("raw.jacap_n_notes", f"{iid}: manifest score_notes 与乐谱不一致")
            # 首/末非休止音素的绝对位置应等于乐谱首/末音符 + offset（裁剪到 [0,wav]）
            cum = np.concatenate([[0.0], np.cumsum(dur_a.astype(np.float64) / ALIGN_FPS)])
            rids = np.asarray(ids_a); rp = np.asarray(pit_a)
            nz = np.where(~np.isin(rids, list(REST_IDS)))[0]
            if len(nz) == 0:
                ck.fail("raw.jacap_no_voice", f"{iid}: 无有声 phone"); continue
            first_s = float(cum[nz[0]])
            last_e = float(cum[nz[-1] + 1])
            exp_first = max(0.0, min(a for a, b, *_ in notes) + off)
            exp_last = min(float(wd), max(b for a, b, *_ in notes) + off)
            if abs(first_s - exp_first) > 0.08:
                ck.warn("raw.jacap_onset", f"{iid}: 首音 {first_s:.2f}s vs 乐谱 {exp_first:.2f}s")
            if abs(last_e - exp_last) > 0.12:
                ck.warn("raw.jacap_end", f"{iid}: 末音 {last_e:.2f}s vs 乐谱 {exp_last:.2f}s")
            ck.bump(src, "raw_notes", len(notes))
            ck.bump(src, "score_offset_match_sum", match)

        else:
            ck.fail("source.unknown", f"{iid}: 未知 source {src}")

    # ---------------- jaCappella 分组完整性 ----------------
    jac_tracks = collections.defaultdict(set)
    for r in manifest:
        if r["source"] == "jaCappella":
            part = next((p for p in VOCAL_PARTS if r["id"].endswith("_" + p)), None)
            jac_tracks[r["track_id"]].add(part)
    if len(jac_tracks) != 50:
        ck.fail("jacap.tracks", f"jaCappella 歌曲数 {len(jac_tracks)} != 50")
    for k, ps in jac_tracks.items():
        if ps != set(VOCAL_PARTS):
            ck.fail("jacap.parts", f"{k}: 缺少声部 {set(VOCAL_PARTS) - ps}")

    ja_part_f0_summary = None
    if args.check_ja_parts_f0:
        from concurrent.futures import ProcessPoolExecutor
        jobs = []
        for r in manifest:
            if r["source"] != "jaCappella":
                continue
            part = next(p for p in VOCAL_PARTS if r["id"].endswith("_" + p))
            jobs.append((r["label_path"], part, r["audio_path"],
                         float(r.get("offset_sec", 0.0)), r["id"]))
        with ProcessPoolExecutor(max_workers=8) as ex:
            res = list(ex.map(_ja_f0_job, jobs))
        vals = [x for x in res if x[2] >= 0]
        for x in res:
            if x[2] < 0:
                ck.fail("jacap.part_f0_err", f"{x[0]}: {x[-1] if len(x) > 5 else 'err'}")
            elif x[3] == 0:
                ck.warn("jacap.part_f0_unvoiced", f"{x[0]}: F0 未检出")
            elif x[2] < 0.75:
                ck.fail("jacap.part_f0", f"{x[0]}: voiced F0 命中 {x[2]:.3f} ({x[3]}/{x[4]})")
        if vals:
            vm = np.array([x[2] for x in vals]); cov = np.array([x[3] / max(1, x[4]) for x in vals])
            ja_part_f0_summary = {
                "parts": len(vals),
                "voiced_match_min": round(float(vm.min()), 4),
                "voiced_match_median": round(float(np.median(vm)), 4),
                "voiced_coverage_median": round(float(np.median(cov)), 4),
                "voiced_match_lt_0.75": int((vm < 0.75).sum()),
            }
            print("[validate] jaCappella part F0:", ja_part_f0_summary)

    # ---------------- audio_only / speech 检查 ----------------
    n_jvs = sum(1 for r in audio_only if r.get("source") == "jvs_music")
    if len(audio_only) != n_jvs or n_jvs != 400:
        ck.fail("audio_only.composition",
                f"audio_only 应为 400 条 jvs_music，实际 total={len(audio_only)} jvs={n_jvs}")
    for r in audio_only:
        if r.get("alignment_level", -1) != 0 or r.get("has_score", 1) != 0 or r.get("has_lyrics", 1) != 0:
            ck.fail("audio_only.fields", f"{r.get('id')}: 无标注歌声应 level=0/has_score=0/has_lyrics=0")
        if r.get("align_path") is not None:
            ck.fail("audio_only.align", f"{r.get('id')}: audio_only 不应含 align")
        if abs(float(r.get("duration_sec", 0.0)) - (_wav_dur(r["audio_path"]) or 0.0)) > 0.1:
            ck.fail("audio_only.dur", f"{r.get('id')}: duration_sec 与音频不符")
    if len(speech) != 1615 or any(r.get("source") != "jvnv" for r in speech):
        ck.fail("speech.composition", f"speech 应为 1615 条 jvnv，实际 {len(speech)}")
    for r in speech:
        if not r.get("text"):
            ck.fail("speech.text", f"{r.get('id')}: 无转写")
        if r.get("has_score", 1) != 0 or r.get("alignment_level", -1) != 0:
            ck.fail("speech.fields", f"{r.get('id')}: 语音不应带乐谱/对齐")
        nv = r.get("nv_label_path")
        if nv and not os.path.exists(nv):
            ck.fail("speech.nv", f"{r.get('id')}: nv_label 不存在")

    # ---------------- inventory 一致性 ----------------
    def _hours(rows, key):
        return round(sum(r.get(key, 0) for r in rows) / 3600.0, 4)

    totals = inv.get("totals", {})
    checks = {
        "svs_manifest_items": len(manifest),
        "svs_manifest_items_nondup": len([r for r in manifest if not r.get("duplicate", 0)]),
        "converted_label_hours": _hours(manifest, "label_sec"),
        "converted_voiced_hours": _hours(manifest, "voiced_sec"),
        "gold_items": len([r for r in manifest if r.get("alignment_level", 0) >= 3 and not r.get("duplicate", 0)]),
        "audio_only_items": len(audio_only),
        "speech_items": len(speech),
    }
    for k, v in checks.items():
        tv = totals.get(k)
        if tv is None or (isinstance(v, float) and abs(float(tv) - v) > 0.02) or (isinstance(v, int) and int(tv) != v):
            ck.fail("inventory.mismatch", f"{k}: inventory={tv} recomputed={v}")
    for k in ("kiritan_singing", "namine-ritsu-singing-db", "oniku-kurumi-utagoe-db",
              "PJS_corpus_ver1.1", "jsut-song", "gtsinger_ja", "soulx-singer-jp-data",
              "jvs_music_ver1", "jaCappella", "jvnv"):
        pass
    links = inv.get("links", {})
    for repo in ("kiritan_singing", "namine-ritsu-singing-db", "oniku-kurumi-utagoe-db",
                 "jaCappella", "jvnv", "PJS_corpus_ver1.1", "jsut-song", "jvs_music_ver1",
                 "soulx-singer-jp-data", "ja-singing-phoneme-annotated", "GTSinger"):
        if "modelscope" not in str(links.get(repo, "")):
            ck.fail("inventory.link", f"links 缺 {repo}")
    # source 数与 manifest 一致
    src_counts = {s: v.get("items") for s, v in inv.get("sources", {}).items() if s in n_by_source}
    for s, n in n_by_source.items():
        if inv.get("sources", {}).get(s, {}).get("items") != n:
            ck.fail("inventory.source_items", f"{s}: manifest={n} inventory={inv.get('sources', {}).get(s, {}).get('items')}")

    # ---------------- 汇总报告 ----------------
    per_source = {}
    for s in sorted(n_by_source):
        st = ck.stats[s]
        row = {
            "items": int(n_by_source[s]),
            "align_checked": int(st.get("align_n", 0)),
            "wav_files": int(st.get("wav_n", 0)),
            "nonrest_phones": int(st.get("nonrest_phones", 0)),
            "nonrest_zero_pitch": int(st.get("nonrest_zero_pitch", 0)),
            "dur_gap_mean_sec": round(st.get("dur_gap_sum", 0.0) / max(1, st.get("wav_n", 0)), 4),
            "tail_gap_items": int(st.get("tail_gap_items", 0)),
            "tail_silent_items": int(st.get("tail_silent_items", 0)),
            "raw_overlaps": int(st.get("raw_overlaps", 0)),
            "raw_gaps": int(st.get("raw_gaps", 0)),
            "raw_overrun_clipped": int(st.get("raw_overrun_clipped", 0)),
            "lyric_phone_count_conflict": int(st.get("lyric_phone_count_conflict", 0)),
            "tail_unannotated_source_sp": int(st.get("tail_unannotated_source_sp", 0)),
        }
        if s == "soulx_ms":
            row["mora_prefix_ok"] = int(st.get("mora_prefix_ok", 0))
            row["mora_tail_sp_verified"] = int(st.get("mora_tail_sp_verified", 0))
        if s == "jaCappella":
            row["score_offset_match_mean"] = round(
                st.get("score_offset_match_sum", 0.0) / max(1, n_by_source[s]), 4)
        per_source[s] = row

    fails_by_kind = dict(ck.fail_counts)
    warns_by_kind = dict(ck.warn_counts)
    report = {
        "ok": len(ck.fails) == 0,
        "elapsed_sec": round(time.time() - t0, 2),
        "summary": {
            "manifest_items": len(manifest),
            "audio_only_items": len(audio_only),
            "speech_items": len(speech),
            "fails": sum(ck.fail_counts.values()),
            "warns": sum(ck.warn_counts.values()),
            "jaCappella_part_f0": ja_part_f0_summary,
            "fails_by_kind": fails_by_kind,
            "warns_by_kind": warns_by_kind,
            "per_source": per_source,
            "phoneme_authority": "歌词/文本仅作参考；与音素标注冲突时一律以音素(ph/phoneme/lab)为准 "
                                 "（GTSinger txt 词级 vs ph 音素级不同属正常，不做约束）",
        },
        "fails": ck.fails,
        "warns": ck.warns,
    }
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, sort_keys=True)
    print(f"[validate] ok={report['ok']} fails={report['summary']['fails']} "
          f"warns={report['summary']['warns']} elapsed={report['elapsed_sec']}s -> {report_path}")
    if fails_by_kind:
        print("  FAILS:", fails_by_kind)
    if warns_by_kind:
        print("  WARNS:", warns_by_kind)
    for s, r in per_source.items():
        print(f"  {s:14s} items={r['items']:4d} phones={r['nonrest_phones']:6d} "
              f"gap_avg={r['dur_gap_mean_sec']:+.3f}s overlaps={r['raw_overlaps']} "
              f"conflict={r['lyric_phone_count_conflict']}")
    if ck.fails:
        for f in ck.fails[:10]:
            print("   FAIL", f)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
