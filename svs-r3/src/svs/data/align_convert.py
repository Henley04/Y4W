"""Canonical dataset -> align npz conversion core (shared by 18_convert_align & real_data_adapters).

格式说明见 DATA_FORMAT.md：align npz 的 phn_dur 单位是 50Hz 帧（秒×50，可为小数），
01_extract_features 会 ×20 转成最终 ms；note_pitch 为逐音素 MIDI（0=休止/无声）。
"""
from __future__ import annotations

import os
import re
import numpy as np

from svs.data.phone_map import load_phone_map, phone_id, split_soulx_token

REST_TOKENS = {"<SP>", "<AP>", "<sp>", "<ap>", "AP", "ap", "br", "BR", "BD",
               "pau", "PAU", "sil", "SIL", "cl", "CL", "q", "ʔ"}
REST_IDS = {1, 2, 3, 4}  # SIL / PAU / BR / CL（统一 ID，映射后再判静音/事件）
ALIGN_FPS = 50.0  # align npz 的 phn_dur 单位：50Hz 帧（可小数）


def _auto_time_scale(max_end):
    """100ns tick 制（Sinsy/Namine/ONIKU/PJS/JSUT）vs 秒制（Kiritan）。

    100ns 文件的末尾值在 1e7 量级（每 1 秒=1e7 tick）；秒制单曲 <1e4 秒。
    """
    return 1e7 if float(max_end) > 1e4 else 1.0


def parse_lab(path, time_scale="auto"):
    """HTK/Sinsy 风格 mono lab（start end label）-> [(start_sec, end_sec, label)]。

    time_scale: "auto"（默认）/ "sec" / "100ns"。
    自动识别兼容 Kiritan 秒制 .lab 与 Namine/ONIKU/PJS 的 100ns .lab。
    """
    raw = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            try:
                s, e = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            if e - s <= 1e-8:
                continue
            raw.append((s, e, parts[2]))
    if not raw:
        raise SystemExit(f"[lab] empty lab: {path}")
    if time_scale == "auto":
        scale = _auto_time_scale(max(e for _, e, _ in raw))
    elif str(time_scale).lower() in ("100ns", "tick", "ticks"):
        scale = 1e7
    elif str(time_scale).lower() in ("sec", "second", "seconds"):
        scale = 1.0
    else:
        raise SystemExit(f"[lab] 未知 time_scale={time_scale!r}")
    return [(s / scale, e / scale, tok) for s, e, tok in raw]


def midi_note_intervals(path):
    """读取 MIDI 为 [(start_sec, end_sec, midi_pitch)]（按 tempo map 换算秒）。"""
    try:
        import mido
    except Exception as exc:  # pragma: no cover - dependency guard
        raise SystemExit(f"[midi] 需要 mido 解析 {path}: {exc}")
    m = mido.MidiFile(path)
    tpb = float(m.ticks_per_beat)
    tempo = 500000.0
    t = 0.0
    active = {}
    notes = []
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


def _pick_note_pitch(s, e, notes):
    if not notes:
        return 0.0
    best, best_ov = None, 0.0
    for a, b, p in notes:
        ov = min(e, b) - max(s, a)
        if ov > best_ov:
            best_ov, best = ov, p
    if best is None:
        # 无重叠（音素间隙/边界抖动）：取中点最近音符
        mid = 0.5 * (s + e)
        d_best = None
        for a, b, p in notes:
            d = 0.0 if a <= mid <= b else min(abs(mid - a), abs(mid - b))
            if d_best is None or d < d_best:
                d_best, best = d, p
    return float(best) if best and best > 0 else 0.0


def lab_to_arrays(lab_path, phone_map=None, time_scale="auto", midi_path=None, dur_sec=None):
    """lab（任意时间制）+ 可选 MIDI -> (phn_id, phn_dur_frames50, note_pitch, warns)。

    用于 Kiritan（秒制 lab+MIDI）、波音リツ/鬼酷瑠璃（100ns lab+MIDI）与 PJS 手工 lab。
    音高逐音素按 MIDI 音符区间最大重叠分配；SIL/PAU/BR/CL 强制 0。
    dur_sec 提供时把超过音频总长的标注裁到音频结束（Namine 有 2 首末尾 pau 超出 0.4-0.5s）。
    相邻音素若重叠（Kiritan 06 有一处标注起点笔误）裁切到前一音素结束，避免后续整体漂移。
    """
    pm = phone_map or load_phone_map()
    segs = parse_lab(lab_path, time_scale=time_scale)
    notes = midi_note_intervals(midi_path) if midi_path else []
    ids, durs, pitches, warns = [], [], [], []
    if midi_path and not notes:
        warns.append(f"MIDI 无音符: {midi_path}")
    prev_end = None
    for s, e, tok in segs:
        if dur_sec is not None:
            if s >= float(dur_sec) - 1e-4:
                warns.append(f"音素 {tok} 起点 {s:.3f}s 超出音频 {float(dur_sec):.3f}s，跳过")
                continue
            if e > float(dur_sec):
                warns.append(f"音素 {tok} 终点 {e:.3f}s 超过音频 {float(dur_sec):.3f}s，裁切")
                e = float(dur_sec)
        if e - s <= 1e-4:
            warns.append(f"音素 {tok} 时长过短跳过")
            continue
        if prev_end is not None and s < prev_end - 1e-4:
            warns.append(f"音素 {tok} 与前音素重叠 {prev_end - s:.4f}s，裁切起点到 {prev_end:.4f}s")
            s = prev_end
            if e - s <= 1e-4:
                warns.append(f"音素 {tok} 裁切后无时长跳过")
                continue
        try:
            pid = phone_id(tok, pm)
        except KeyError as exc:
            raise SystemExit(f"[lab] {os.path.basename(lab_path)} 未知音素 {tok!r}: {exc}")
        ids.append(pid)
        durs.append((e - s) * ALIGN_FPS)
        pitches.append(0.0 if pid in REST_IDS else _pick_note_pitch(s, e, notes))
        prev_end = e
    if not ids:
        raise SystemExit(f"[lab] 转换后无有效音素: {lab_path}")
    return (np.asarray(ids, dtype=np.int64),
            np.asarray(durs, dtype=np.float32),
            np.asarray(pitches, dtype=np.float32), warns)


def parse_hts_label(path, time_scale="auto"):
    """JSUT-song HTS full-context label -> [(start_sec, end_sec, phone, f0_midi)]。

    行格式：`0 13500000 p@xx^xx-pau+d=e_xx... /F:69#...`
    前两列是 100ns tick 起止，第三列 `type@prev2^prev-current+next...` 的 current
    为音素名；`/F:` 后第一个整数即 MIDI 音高（pau/sil/br/cl 强制 0）。
    """
    raw = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                s, e = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            tok = parts[2]
            if "@" in tok:
                rest = tok.split("@", 1)[1]
                cur = rest.split("-", 1)[1].split("+", 1)[0] if ("-" in rest and "+" in rest) else tok
            else:
                cur = tok
            m = re.search(r"/F:(-?\d+)", line)
            pitch = float(m.group(1)) if m else 0.0
            raw.append((s, e, cur, pitch))
    if not raw:
        raise SystemExit(f"[hts] empty label: {path}")
    scale = (_auto_time_scale(max(e for _, e, _, _ in raw))
             if time_scale == "auto" else
             (1e7 if str(time_scale).lower() in ("100ns", "tick", "ticks") else 1.0))
    return [(s / scale, e / scale, cur, p) for s, e, cur, p in raw]


def hts_label_to_arrays(label_path, phone_map=None, time_scale="auto"):
    pm = phone_map or load_phone_map()
    segs = parse_hts_label(label_path, time_scale=time_scale)
    ids, durs, pitches, warns = [], [], [], []
    for s, e, tok, pitch in segs:
        if e - s <= 1e-4:
            warns.append(f"{tok} 时长过短跳过")
            continue
        try:
            pid = phone_id(tok, pm)
        except KeyError as exc:
            raise SystemExit(f"[hts] {os.path.basename(label_path)} 未知音素 {tok!r}: {exc}")
        ids.append(pid)
        durs.append((e - s) * ALIGN_FPS)
        pitches.append(0.0 if pid in REST_IDS else (float(pitch) if pitch > 0 else 0.0))
    if not ids:
        raise SystemExit(f"[hts] 转换后无有效音素: {label_path}")
    return (np.asarray(ids, dtype=np.int64),
            np.asarray(durs, dtype=np.float32),
            np.asarray(pitches, dtype=np.float32), warns)


def _wav_duration(path):
    if not path:
        return None
    import soundfile as sf
    info = sf.info(path)
    return info.frames / float(info.samplerate)


def _note_intervals(word):
    """返回 (intervals[(start,end)], pitches[]) 绝对秒；不修改输入。"""
    notes = [float(x) for x in (word.get("note") or [])]
    if not notes:
        return [], []
    st = float(word.get("start_time", 0.0))
    en = float(word.get("end_time", st + 1e-3))
    ns = word.get("note_start")
    ne = word.get("note_end")
    if isinstance(ns, list) and isinstance(ne, list) and len(ns) >= len(notes) and len(ne) >= len(notes):
        return [(float(ns[i]), float(ne[i])) for i in range(len(notes))], notes
    nd = word.get("note_dur")
    if isinstance(nd, list) and len(nd) >= len(notes):
        d = np.asarray(nd[:len(notes)], dtype=np.float64)
        d = np.where(np.isfinite(d) & (d > 0), d, 0.0)
        if d.sum() <= 1e-9:
            d = np.ones(len(notes))
        # 归一化到 word 时长（STARS 的 note_dur 常与 word 边界不完全一致）
        span = max(en - st, 1e-3)
        d = d / d.sum() * span
        edges = st + np.concatenate([[0.0], np.cumsum(d)])
        return [(float(edges[i]), float(edges[i + 1])) for i in range(len(notes))], notes
    # 单音/无时长：整词一个音符区间
    return [(st, en)] * len(notes), notes


def _pick_pitch(a, b, intervals, pitches, is_rest=False):
    if is_rest or not pitches:
        return 0.0
    best, best_ov = None, -1.0
    mid = 0.5 * (a + b)
    for (s, e), p in zip(intervals, pitches):
        ov = max(0.0, min(b, e) - max(a, s))
        if ov > best_ov:
            best_ov, best = ov, p
    if best_ov <= 0:
        # 无重叠时取中点最近的音符
        dists = [min(abs(mid - s), abs(mid - e)) for s, e in intervals]
        best = pitches[int(np.argmin(dists))]
    return float(best) if best and best > 0 else 0.0


def _detect_base(word, ps, pe, time_base):
    st = float(word.get("start_time", 0.0))
    en = float(word.get("end_time", st))
    if time_base == "relative":
        return st
    if time_base == "absolute":
        return 0.0
    # auto：GTSinger 绝对时间 ph 与 word 时间同量级；STARS 相对时间首值≈0
    if st > 0.05 and ps and abs(ps[0] - st) <= 0.05 and all(
            st - 0.08 <= x <= en + 0.08 for x in (ps[0], pe[-1])):
        return 0.0
    return st


def words_to_arrays(words, phone_map=None, dur_sec=None, time_base="auto"):
    """word JSON 列表 -> (phn_id, phn_dur_frames50, note_pitch, notes)。"""
    pm = phone_map or load_phone_map()
    ids, durs, pitches = [], [], []
    warns = []
    max_end = float(dur_sec) if dur_sec else max(
        [float(w.get("end_time", 0.0)) for w in words] + [0.0])
    for wi, w in enumerate(words):
        ph = w.get("ph") or []
        ps = [float(x) for x in (w.get("ph_start") or [])]
        pe = [float(x) for x in (w.get("ph_end") or [])]
        n = min(len(ph), len(ps), len(pe))
        if n == 0:
            continue
        base = _detect_base(w, ps, pe, time_base)
        intervals, npitch = _note_intervals(w)
        for i in range(n):
            a, b = base + ps[i], base + pe[i]
            a = max(0.0, min(a, max_end))
            b = max(0.0, min(b, max_end))
            if b - a <= 1e-4:
                warns.append(f"word#{wi} ph#{i} {ph[i]} 零/负时长被跳过")
                continue
            token = str(ph[i]).strip()
            try:
                pid = phone_id(token, pm)
            except KeyError as exc:
                raise SystemExit(f"[convert] word#{wi} 未知音素 {token!r}: {exc}")
            is_rest = token in REST_TOKENS
            if pid in REST_IDS:
                is_rest = True
            pitch = _pick_pitch(a, b, intervals, npitch, is_rest=is_rest)
            ids.append(pid); durs.append(b - a); pitches.append(pitch)
    if not ids:
        raise SystemExit("[convert] 转换后无有效音素（检查时间基准/标注内容）")
    ids = np.asarray(ids, dtype=np.int64)
    durs = (np.asarray(durs, dtype=np.float64) * ALIGN_FPS).astype(np.float32)
    pitches = np.asarray(pitches, dtype=np.float32)
    return ids, durs, pitches, warns


def soulx_entry_to_arrays(entry, phone_map=None):
    """SoulX metadata 单条 entry -> align arrays（note-level token + ph_weight）。"""
    pm = phone_map or load_phone_map()
    toks = str(entry.get("phoneme", "")).split()
    durs = [float(x) for x in str(entry.get("duration", "")).split()]
    pitches = [float(x) for x in str(entry.get("note_pitch", "")).split()]
    weights = str(entry.get("ph_weight", "")).split()
    if not (len(toks) == len(durs) == len(pitches)):
        raise SystemExit(f"[soulx] phoneme/duration/note_pitch 长度不一致: "
                         f"{len(toks)}/{len(durs)}/{len(pitches)}")
    ids, fdurs, fpitches, warns = [], [], [], []
    for k, (tok, dur, pit) in enumerate(zip(toks, durs, pitches)):
        if dur <= 0:
            continue
        if tok in REST_TOKENS or tok.startswith("<"):
            parts = [tok]
            ws = [1.0]
            is_rest = True
        else:
            parts = split_soulx_token(tok)
            is_rest = False
            w = weights[k] if k < len(weights) else "-"
            if w and w != "-":
                vals = [float(x) for x in w.split(",") if x.strip() != ""]
                if len(vals) == len(parts) and sum(vals) > 0:
                    ws = vals
                else:
                    warns.append(f"token#{k} {tok} ph_weight 数({len(vals)})与音素数({len(parts)})不符，均分")
                    ws = [1.0] * len(parts)
            else:
                ws = [1.0] * len(parts)
        sw = sum(ws)
        for part, wv in zip(parts, ws):
            try:
                pid = phone_id(part, pm)
            except KeyError as exc:
                raise SystemExit(f"[soulx] token#{k} 未知音素 {part!r}: {exc}")
            ids.append(pid)
            fdurs.append(dur * float(wv) / sw * ALIGN_FPS)
            fpitches.append(0.0 if (is_rest or pid in REST_IDS) else float(pit))
    if not ids:
        raise SystemExit("[soulx] 转换后无有效音素")
    return (np.asarray(ids, dtype=np.int64), np.asarray(fdurs, dtype=np.float32),
            np.asarray(fpitches, dtype=np.float32), warns)


def gtsinger_official_item_to_arrays(item, phone_map=None):
    """GTSinger 原始仓库 processed/<lang>/metadata.json 的单条 item -> align arrays。

    字段：ph（可带 _ja 后缀，如 a_ja / i̥_ja / <SP> / <AP>）、ph_durs（秒）、
    ep_pitches（逐音素 MIDI，0=休止/无声）。<SP> -> PAU/SIL，<AP> -> BR（呼吸），
    两者强制 pitch=0；其余音素按词表映射（去 _ja 后缀）。
    """
    pm = phone_map or load_phone_map()
    ph = list(item.get("ph") or [])
    durs = list(item.get("ph_durs") or [])
    pitches = list(item.get("ep_pitches") or item.get("note_pitch") or [])
    if not ph or not durs:
        raise SystemExit("[gtsinger-official] item 缺 ph / ph_durs")
    if len(ph) != len(durs):
        raise SystemExit(f"[gtsinger-official] ph({len(ph)}) 与 ph_durs({len(durs)}) 长度不一致")
    if pitches and len(pitches) != len(ph):
        raise SystemExit(f"[gtsinger-official] ep_pitches({len(pitches)}) 与 ph({len(ph)}) 长度不一致")
    ids, fdurs, fpitches, warns = [], [], [], []
    for k, (tok, dur) in enumerate(zip(ph, durs)):
        try:
            d = float(dur)
        except Exception:
            d = 0.0
        if not (d > 0):
            warns.append(f"ph#{k} {tok} 非正时长跳过")
            continue
        t = str(tok).strip()
        if t.endswith("_ja"):
            t = t[:-3]
        tl = t.lower()
        try:
            pid = phone_id(t, pm)
        except KeyError as exc:
            raise SystemExit(f"[gtsinger-official] ph#{k} 未知音素 {tok!r}（去后缀={t!r}）: {exc}")
        is_rest = tl in ("<sp>", "<ap>", "pau", "sil", "sp", "ap", "br", "bd")
        if pid in REST_IDS:
            is_rest = True
        p = 0.0
        if not is_rest and pitches:
            try:
                pv = float(pitches[k])
                p = pv if pv > 0 else 0.0
            except Exception:
                p = 0.0
        ids.append(pid)
        fdurs.append(d * ALIGN_FPS)
        fpitches.append(p)
    if not ids:
        raise SystemExit("[gtsinger-official] 转换后无有效音素")
    return (np.asarray(ids, dtype=np.int64), np.asarray(fdurs, dtype=np.float32),
            np.asarray(fpitches, dtype=np.float32), warns)


def parse_pjs_lab(path):
    """HTK lab（自动识别 100ns tick / 秒制）-> [(start_sec, end_sec, label)]。"""
    return parse_lab(path, time_scale="auto")


def pjs_to_arrays(lab_path, phone_map=None, pitch_source="none", wav_path=None):
    pm = phone_map or load_phone_map()
    segs = parse_pjs_lab(lab_path)
    if not segs:
        raise SystemExit(f"[pjs] empty lab: {lab_path}")
    f0 = None
    if pitch_source == "f0":
        if not wav_path:
            raise SystemExit("[pjs] --pitch-from-f0 需要 --wav")
        import soundfile as sf
        from svs.utils.world_backend import get_world_backend
        pw = get_world_backend()
        wav, sr = sf.read(wav_path, dtype="float64")
        if wav.ndim > 1:
            wav = wav.mean(1)
        _f0, t = pw.dio(wav, sr, frame_period=5.0)
        f0 = pw.stonemask(wav, _f0, t, sr)
        t = np.asarray(t)
    ids, durs, pitches = [], [], []
    for s, e, tok in segs:
        try:
            pid = phone_id(tok, pm)
        except KeyError as exc:
            raise SystemExit(f"[pjs] 未知音素 {tok!r}: {exc}（可加入 config/phone_map_ja.json）")
        ids.append(pid)
        durs.append((e - s) * ALIGN_FPS)
        p = 0.0
        if pitch_source == "f0" and tok not in REST_TOKENS and f0 is not None:
            m = (t >= s) & (t < e)
            vv = f0[m]
            vv = vv[vv > 0]
            if vv.size > 0 and vv.size >= 0.2 * max(1, int(m.sum())):
                p = float(round(69.0 + 12.0 * np.log2(np.median(vv) / 440.0)))
        pitches.append(p)
    return (np.asarray(ids, dtype=np.int64), np.asarray(durs, dtype=np.float32),
            np.asarray(pitches, dtype=np.float32), [])


