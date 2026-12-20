#!/usr/bin/env python3
"""统一对齐格式转换器（训练数据格式契约 §Layer B；核心实现见 svs/data/align_convert.py）。

支持格式：
  - gtsinger : word JSON 列表，ph_start/ph_end 为绝对秒（GTSinger 原生）；
  - gtsinger-official : 原始仓库 processed/<lang>/metadata.json 单条 item
               （ph/ph_durs/ep_pitches；<SP>→PAU、<AP>→BR 呼吸）；
  - stars    : 同结构，ph_start/ph_end 相对 word start（STARS/音素标注集）；
               通过 --time-base auto 自动识别相对/绝对时间基准；
  - soulx    : metadata_ja.json / metadata_mora_main.json 的单条 entry
               （phoneme token 如 jp_n-o-k-o、duration、note_pitch、ph_weight）；
  - pjs-lab  : HTK mono lab（自动识别 100ns tick / 秒制，romaji 音素）；可配 --midi
               取音高，否则需 --pitch-from-f0 或 --allow-zero-pitch（后者仅辅助）。
  - lab      : 通用 HTK/Sinsy lab（自动识别秒制/100ns；Kiritan/波音リツ/ONIKU/PJS 均适用）
               + 可选 --midi（逐音素按音符重叠分配 MIDI 音高）；
  - hts      : JSUT-song HTS full-context label（100ns；phoneme 在 -current+，/F: 为 MIDI）。

输出 align npz（供 01_extract_features.py --align-cmd）：
  phn_id int64[L]（config/phone_map_ja.json 统一 ID）
  phn_dur float32[L] **50Hz 帧数**（秒×50，可小数；01 ×20 -> ms，保留约 0.4ms 精度）
  note_pitch float32[L]（逐音素 MIDI，0=休止/无声；按音符与音素区间最大重叠分配）

用法：
  python scripts/18_convert_align.py --format gtsinger --label label/xxx.json \
      --wav audio/xxx.wav --out align/xxx.npz
  python scripts/18_convert_align.py --format stars --label-dir label --wav audio/xxx.wav --out ...
  python scripts/18_convert_align.py --format soulx --metadata metadata_mora_main.json \
      --entry ja_JA-Soprano-1_00099df0_0000 --out align/xxx.npz
  python scripts/18_convert_align.py --format pjs-lab --lab pjs001.lab --wav pjs001.wav \
      --pitch-from-f0 --out align/pjs001.npz
  python scripts/18_convert_align.py --self-test
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from svs.data.phone_map import load_phone_map, phone_id
from svs.data.align_convert import (ALIGN_FPS, REST_TOKENS, _wav_duration,
                                    words_to_arrays, soulx_entry_to_arrays,
                                    gtsinger_official_item_to_arrays,
                                    parse_pjs_lab, pjs_to_arrays, parse_lab,
                                    lab_to_arrays, hts_label_to_arrays)


def _save(out, ids, durs, pitches, note_source="score"):
    if not str(out).endswith(".npz"):
        out = str(out) + ".npz"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, phn_id=ids, phn_dur=durs.astype(np.float32),
             note_pitch=pitches.astype(np.float32),
             note_source=np.array(str(note_source)))
    return out


def self_test():
    pm = load_phone_map()
    # 1) GTSinger absolute
    g = [{"word": "は", "start_time": 1.66, "end_time": 3.49,
          "ph": ["h", "a"], "ph_start": [1.66, 1.69], "ph_end": [1.69, 3.49],
          "note": [61], "note_dur": [1.83], "note_start": [1.66], "note_end": [3.49]}]
    ids, dur, pit, _ = words_to_arrays(g, pm, time_base="auto")
    assert ids.tolist() == [phone_id("h", pm), phone_id("a", pm)], ids
    assert abs(dur.sum() / 50.0 - 1.83) < 1e-3 and pit.tolist() == [61.0, 61.0], (dur, pit)
    # 2) STARS relative
    s = [{"word": "が", "start_time": 0.891, "end_time": 0.997,
          "ph": ["ɡ", "a"], "ph_start": [0.0, 0.016], "ph_end": [0.016, 0.107],
          "note": [69, 62], "note_dur": [0.091, 0.144]}]
    ids, dur, pit, _ = words_to_arrays(s, pm, time_base="auto")
    assert ids.tolist() == [phone_id("ɡ", pm), phone_id("a", pm)]
    assert abs(dur.sum() / 50.0 - 0.106) < 1e-3 and pit.tolist() == [69.0, 62.0], pit
    # 3) SoulX metadata entry
    e = {"phoneme": "jp_s-a <SP> jp_n-o-k-o", "duration": "0.5 0.2 1.0",
         "note_pitch": "60 0 62", "ph_weight": "0.2,0.8 - 0.1,0.2,0.3,0.4", "time": [0, 1700]}
    ids, dur, pit, _ = soulx_entry_to_arrays(e, pm)
    assert len(ids) == 7 and abs(dur.sum() / 50.0 - 1.7) < 1e-4, (len(ids), dur.sum())
    assert pit[0] == 60.0 and pit[1] == 60.0 and pit[2] == 0.0 and pit[3] == 62.0
    # 4) PJS lab parse
    import tempfile
    p = os.path.join(tempfile.gettempdir(), "pjs_probe.lab")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("0 10000000 pau\n10000000 20000000 k\n20000000 50000000 a\n")
    ids, dur, pit, _ = pjs_to_arrays(p, pm, pitch_source="none")
    assert ids.tolist() == [phone_id("pau", pm), phone_id("k", pm), phone_id("a", pm)]
    assert abs(dur.sum() / 50.0 - 5.0) < 1e-5 and pit.tolist() == [0.0, 0.0, 0.0]
    os.remove(p)
    # 5) GTSinger 原始 metadata：<AP> 必须是 BR(3) 且 pitch=0；去 _ja 后缀
    item = {"ph": ["<SP>", "k_ja", "a_ja", "<AP>"],
            "ph_durs": [0.1, 0.05, 0.2, 0.15],
            "ep_pitches": [0, 60, 60, 0]}
    ids, dur, pit, _ = gtsinger_official_item_to_arrays(item, pm)
    assert ids.tolist() == [phone_id("PAU", pm), phone_id("k", pm),
                            phone_id("a", pm), phone_id("BR", pm)], ids
    assert abs(dur.sum() / 50.0 - 0.5) < 1e-5 and pit.tolist() == [0.0, 60.0, 60.0, 0.0]
    # 6) 通用 lab：秒制/100ns 自动识别 + 新别名（dy/Edge）+ MIDI 音高分配
    from svs.data.align_convert import lab_to_arrays, hts_label_to_arrays, parse_lab
    import tempfile
    d = tempfile.gettempdir()
    p_sec = os.path.join(d, "probe_sec.lab")
    p_tick = os.path.join(d, "probe_tick.lab")
    with open(p_sec, "w", encoding="utf-8") as fh:
        fh.write("0.0 0.5 pau\n0.5 0.7 dy\n0.7 1.0 a\n1.0 1.05 Edge\n1.05 1.2 a\n")
    with open(p_tick, "w", encoding="utf-8") as fh:
        fh.write("0 5000000 pau\n5000000 7000000 dy\n7000000 10000000 a\n")
    s_sec = parse_lab(p_sec, "auto")
    s_tick = parse_lab(p_tick, "auto")
    assert abs(s_sec[-1][1] - 1.2) < 1e-6 and abs(s_tick[-1][1] - 1.0) < 1e-6, (s_sec[-1], s_tick[-1])
    ids, dur, pit, _ = lab_to_arrays(p_sec, pm, "auto", None)
    assert ids.tolist() == [2, phone_id("dʲ", pm), 6, 4, 6], ids
    assert pit.tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]
    # MIDI：若已安装 mido，验证音高按 MIDI 音符分配
    try:
        import mido
        mp = os.path.join(d, "probe.mid")
        mm = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack(); mm.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
        tr.append(mido.Message("note_on", note=64, velocity=100, time=0))
        tr.append(mido.Message("note_off", note=64, velocity=0, time=480))
        mm.save(mp)
        ids, dur, pit, _ = lab_to_arrays(p_sec, pm, "auto", mp)
        assert pit.tolist() == [0.0, 64.0, 64.0, 0.0, 64.0], pit
        os.remove(mp)
    except ImportError:
        pass
    # HTS full-context label：100ns 时间 + -current+ 音素 + /F: 音高
    p_hts = os.path.join(d, "probe_jsut.lab")
    with open(p_hts, "w", encoding="utf-8") as fh:
        fh.write("0 13500000 p@xx^xx-pau+d=e_xx /F:69#7\n"
                 "13500000 13950000 c@xx^pau-d+e=N_xx /F:69#7\n"
                 "13950000 17350000 v@pau^d-e+N=d_00 /F:62#2\n")
    ids, dur, pit, _ = hts_label_to_arrays(p_hts, pm, "auto")
    assert ids.tolist() == [2, 11, 14] and abs(dur.sum() / 50.0 - 1.735) < 1e-4 and pit.tolist() == [0.0, 69.0, 62.0], (ids, dur, pit)
    os.remove(p_sec); os.remove(p_tick); os.remove(p_hts)
    print("[self-test] ALL PASS (gtsinger-abs / stars-rel / soulx-weight / pjs-lab / gtsinger-official / lab-sec+100ns+midi / hts-jsut)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--format", choices=["gtsinger", "gtsinger-official", "stars", "soulx",
                                       "pjs-lab", "lab", "hts"], required=False)
    p.add_argument("--label", default=None, help="gtsinger/stars 单 JSON 文件；hts 标签文件")
    p.add_argument("--label-dir", default=None, help="按 wav 文件名匹配 label/<utt>.json 或 .lab")
    p.add_argument("--wav", default=None)
    p.add_argument("--metadata", default=None, help="soulx metadata_*.json")
    p.add_argument("--entry", default=None, help="soulx entry key")
    p.add_argument("--lab", default=None, help="HTK/Sinsy lab 文件；或 --lab-dir")
    p.add_argument("--lab-dir", default=None)
    p.add_argument("--midi", default=None, help="lab/hts 可选 MIDI 音高来源（不和 --pitch-from-f0 同用）")
    p.add_argument("--phone-map", default=None)
    p.add_argument("--time-base", choices=["auto", "relative", "absolute"], default="auto")
    p.add_argument("--time-scale", choices=["auto", "sec", "100ns"], default="auto",
                   help="lab/hts 时间单位自动识别（秒制 Kiritan / 100ns Namine|ONIKU|PJS|JSUT）")
    p.add_argument("--pitch-from-f0", action="store_true")
    p.add_argument("--allow-zero-pitch", action="store_true")
    p.add_argument("--out", required=False)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if not args.format:
        p.error("需要 --format 或 --self-test")
    pm = load_phone_map(args.phone_map)
    dur_sec = _wav_duration(args.wav)
    note_source = "score"
    if args.format in ("gtsinger", "stars"):
        label = args.label
        if not label and args.label_dir:
            utt = os.path.splitext(os.path.basename(args.wav or ""))[0]
            label = os.path.join(args.label_dir, utt + ".json")
        if not label or not os.path.exists(label):
            raise SystemExit(f"[convert] 缺少 label: {label}")
        words = json.load(open(label, "r", encoding="utf-8"))
        if not isinstance(words, list):
            raise SystemExit(f"[convert] label 须为词条数组: {label}")
        ids, dur, pit, warns = words_to_arrays(words, pm, dur_sec, args.time_base)
    elif args.format == "gtsinger-official":
        if not args.metadata or not os.path.exists(args.metadata):
            raise SystemExit("[convert] gtsinger-official 需要 --metadata processed/Japanese/metadata.json")
        meta = json.load(open(args.metadata, "r", encoding="utf-8"))
        if isinstance(meta, list):
            items = meta
        elif isinstance(meta, dict):
            if isinstance(meta.get("data"), list):
                items = meta["data"]
            elif all(isinstance(v, dict) and "ph" in v for v in meta.values()):
                items = list(meta.values())
            else:
                items = []
                for v in meta.values():
                    if isinstance(v, list) and v and isinstance(v[0], dict):
                        items.extend(v)
        else:
            items = []
        if not isinstance(items, list) or not items:
            raise SystemExit("[convert] metadata 须为 item 列表（或含 item 列表的 split 字典）")
        item = None
        if args.entry is not None:
            for it in items:
                if isinstance(it, dict) and str(it.get("item_name")) == str(args.entry):
                    item = it; break
            if item is None and str(args.entry).isdigit():
                idx = int(args.entry)
                if 0 <= idx < len(items):
                    item = items[idx]
        if item is None:
            raise SystemExit(f"[convert] 未找到 entry={args.entry!r}（可用 item_name 或数字索引，共 {len(items)} 条）")
        ids, dur, pit, warns = gtsinger_official_item_to_arrays(item, pm)
        if dur_sec:
            total = dur.sum() / ALIGN_FPS
            if abs(total - dur_sec) > 0.15:
                warns.append(f"metadata 时长 {total:.2f}s 与 wav {dur_sec:.2f}s 偏差 >0.15s")
    elif args.format == "soulx":
        if not args.metadata or not os.path.exists(args.metadata):
            raise SystemExit("[convert] soulx 需要 --metadata")
        meta = json.load(open(args.metadata, "r", encoding="utf-8"))
        entry = meta.get(args.entry) if args.entry else None
        if entry is None:
            if isinstance(meta, dict) and "phoneme" in meta:
                entry = meta
            else:
                raise SystemExit(f"[convert] metadata 中无 entry={args.entry!r}")
        ids, dur, pit, warns = soulx_entry_to_arrays(entry, pm)
        if dur_sec:
            total = dur.sum() / ALIGN_FPS
            if abs(total - dur_sec) > 0.15:
                warns.append(f"metadata 时长 {total:.2f}s 与 wav {dur_sec:.2f}s 偏差 >0.15s")
    elif args.format == "hts":
        label = args.label
        if not label and args.label_dir:
            utt = os.path.splitext(os.path.basename(args.wav or ""))[0]
            label = os.path.join(args.label_dir, utt + ".lab")
        if not label or not os.path.exists(label):
            raise SystemExit(f"[convert] 缺少 HTS label: {label}")
        ids, dur, pit, warns = hts_label_to_arrays(label, pm, args.time_scale)
    else:  # lab / pjs-lab
        lab = args.lab
        if not lab and args.lab_dir:
            utt = os.path.splitext(os.path.basename(args.wav or ""))[0]
            lab = os.path.join(args.lab_dir, utt + ".lab")
        if not lab or not os.path.exists(lab):
            raise SystemExit(f"[convert] 缺少 lab: {lab}")
        midi = args.midi
        if not midi:
            guess = os.path.splitext(lab)[0] + ".mid"
            midi = guess if os.path.exists(guess) else None
        if args.pitch_from_f0:
            ids, dur, pit, warns = pjs_to_arrays(lab, pm, "f0", args.wav)
            note_source = "f0_pseudo"
        elif midi and os.path.exists(midi):
            ids, dur, pit, warns = lab_to_arrays(lab, pm, args.time_scale, midi, dur_sec=args.wav and dur_sec)
            note_source = "score"
        elif args.allow_zero_pitch:
            ids, dur, pit, warns = lab_to_arrays(lab, pm, args.time_scale, None, dur_sec=args.wav and dur_sec)
            note_source = "none"
        else:
            raise SystemExit("[convert] lab 无 MIDI 音高：请提供 --midi、--pitch-from-f0（需 --wav）"
                             "或显式 --allow-zero-pitch（仅作音素/语音辅助，不可直入 SVS 训练）")
    if not args.out:
        p.error("需要 --out")
    out = _save(args.out, ids, dur, pit, note_source)
    for w in warns[:5]:
        print(f"[convert][warn] {w}")
    print(f"[convert] {args.format}: L={len(ids)} total={dur.sum()/ALIGN_FPS:.2f}s "
          f"pitch[{(pit>0).sum()}/{len(pit)} voiced] -> {out}")


if __name__ == "__main__":
    main()
