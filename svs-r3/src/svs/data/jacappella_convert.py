"""jaCappella MusicXML 乐谱 + 分轨音频 -> align npz（与统一词表一致）。

关键事实（2026-12-19 实测）：
- MusicXML 是 Symbolic 乐谱（固定 tempo，无演奏偏移）；音频分轨在开头有每曲不同的
  静音/预备拍，等价于一个**每曲常数时间偏移**。用 lead_vocal 音频 F0 与 P1 乐谱音高
  做全局偏移搜索（音符中点 ±1 半音命中率）可对齐：50 曲实测 90%-100%。
- `*_SVS.musicxml` 的日语歌词已按 SVS 变音改写（は→わ、へ→え 等），以其作为歌词来源；
  假名 mora→音素的规范映射取自 SoulX/GTSinger 训练标注实测（与 `config/phone_map_ja.json`
  对齐），非词汇 scat 音节（AH/TUM/LA…）按罗马字近似映射（无 phoneme 权威标注）。
- 每个音符/连音(melisma)分配一个音素序列：多 mora 歌词按 mora 等分，辅音/元音按
  典型比例拆分；休止/间隙/首尾静音以 `PAU=2` 补齐，使 `sum(phn_dur)` 等于整段音频时长。
- 已知启发式：曲内无 mora 级真实边界（只有音符级乐谱+全局偏移），因此输出标为
  `alignment_level=3` / `note_source='score'`，并附 `offset`/`pitch_match` 供审计。
"""
from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from collections import OrderedDict

import numpy as np

from svs.data.align_convert import ALIGN_FPS, REST_IDS
from svs.data.phone_map import phone_id

# ----------------------------- kana -> phones -----------------------------
# 规范映射：从 soulx metadata_ms 中 text(假名) 与 phoneme 的同条对齐统计得到；
# 大写/片假名统一转平假名后查表。少量未出现 mora 由规则补齐（见 _mora_phones）。
KANA_PHONES = {
    'あ': ('a',), 'い': ('i',), 'う': ('ɯ',), 'え': ('e',), 'お': ('o',),
    'か': ('k', 'a'), 'き': ('k', 'i'), 'く': ('k', 'ɯ'), 'け': ('k', 'e'), 'こ': ('k', 'o'),
    'が': ('ɡ', 'a'), 'ぎ': ('ɡ', 'i'), 'ぐ': ('ɡ', 'ɯ'), 'げ': ('ɡ', 'e'), 'ご': ('ɡ', 'o'),
    'さ': ('s', 'a'), 'し': ('ɕ', 'i'), 'す': ('s', 'ɯ'), 'せ': ('s', 'e'), 'そ': ('s', 'o'),
    'ざ': ('z', 'a'), 'じ': ('dʑ', 'i'), 'ず': ('z', 'ɯ'), 'ぜ': ('z', 'e'), 'ぞ': ('z', 'o'),
    'た': ('t', 'a'), 'ち': ('tɕ', 'i'), 'つ': ('ts', 'ɯ'), 'て': ('t', 'e'), 'と': ('t', 'o'),
    'だ': ('d', 'a'), 'ぢ': ('dʑ', 'i'), 'づ': ('z', 'ɯ'), 'で': ('d', 'e'), 'ど': ('d', 'o'),
    'な': ('n', 'a'), 'に': ('n', 'i'), 'ぬ': ('n', 'ɯ'), 'ね': ('n', 'e'), 'の': ('n', 'o'),
    'は': ('h', 'a'), 'ひ': ('h', 'i'), 'ふ': ('ɸ', 'ɯ'), 'へ': ('h', 'e'), 'ほ': ('h', 'o'),
    'ば': ('b', 'a'), 'び': ('b', 'i'), 'ぶ': ('b', 'ɯ'), 'べ': ('b', 'e'), 'ぼ': ('b', 'o'),
    'ぱ': ('p', 'a'), 'ぴ': ('p', 'i'), 'ぷ': ('p', 'ɯ'), 'ぺ': ('p', 'e'), 'ぽ': ('p', 'o'),
    'ま': ('m', 'a'), 'み': ('m', 'i'), 'む': ('m', 'ɯ'), 'め': ('m', 'e'), 'も': ('m', 'o'),
    'や': ('j', 'a'), 'ゆ': ('j', 'ɯ'), 'よ': ('j', 'o'),
    'ら': ('ɾ', 'a'), 'り': ('ɾ', 'i'), 'る': ('ɾ', 'ɯ'), 'れ': ('ɾ', 'e'), 'ろ': ('ɾ', 'o'),
    'わ': ('w', 'a'), 'を': ('o',), 'ん': ('N',),
    'っ': ('cl',), 'ー': (),
    # 拗音/外来音（规范映射）
    'きゃ': ('kʲ', 'a'), 'きゅ': ('kʲ', 'ɯ'), 'きょ': ('kʲ', 'o'),
    'ぎゃ': ('ɡ', 'a'), 'ぎゅ': ('ɡ', 'ɯ'), 'ぎょ': ('ɡ', 'o'),
    'しゃ': ('ɕ', 'a'), 'しゅ': ('ɕ', 'ɯ'), 'しょ': ('ɕ', 'o'), 'しぇ': ('ɕ', 'e'),
    'じゃ': ('dʑ', 'a'), 'じゅ': ('dʑ', 'ɯ'), 'じょ': ('dʑ', 'o'), 'じぇ': ('dʑ', 'e'),
    'ちゃ': ('tɕ', 'a'), 'ちゅ': ('tɕ', 'ɯ'), 'ちょ': ('tɕ', 'o'), 'ちぇ': ('tɕ', 'e'),
    'ちぁ': ('tɕ', 'a'),
    'にゃ': ('ɲ', 'a'), 'にゅ': ('ɲ', 'ɯ'), 'にょ': ('ɲ', 'o'),
    'ひょ': ('ç', 'o'), 'ひゃ': ('ç', 'a'), 'ひゅ': ('ç', 'ɯ'),
    'びゃ': ('bʲ', 'a'), 'びゅ': ('bʲ', 'ɯ'), 'びょ': ('bʲ', 'o'),
    'ぴゃ': ('pʲ', 'a'), 'ぴゅ': ('pʲ', 'ɯ'), 'ぴょ': ('pʲ', 'o'),
    'みゃ': ('mʲ', 'a'), 'みゅ': ('mʲ', 'ɯ'), 'みょ': ('mʲ', 'o'),
    'りゃ': ('ɾʲ', 'a'), 'りゅ': ('ɾʲ', 'ɯ'), 'りょ': ('ɾʲ', 'o'),
    'いぇ': ('j', 'e'), 'うぃ': ('w', 'i'), 'うぉ': ('w', 'o'),
    'ふぁ': ('ɸ', 'a'), 'ふぃ': ('ɸ', 'i'), 'ふぇ': ('ɸ', 'e'), 'ふぉ': ('ɸ', 'o'),
    'てぃ': ('t', 'i'), 'でぃ': ('d', 'i'), 'とぅ': ('t', 'ɯ'), 'どぅ': ('d', 'ɯ'),
    'つぁ': ('ts', 'a'), 'つぃ': ('ts', 'i'), 'すぃ': ('s', 'i'),
    'くぅ': ('k', 'w', 'ɯ'),
}

_VOWELS = "aiueo"
_TO_HIRA = {chr(c): chr(c - 0x60) for c in range(0x30A1, 0x30F7)}
_SMALL_VOWEL = {'ゃ': 'a', 'ゅ': 'ɯ', 'ょ': 'o', 'ぁ': 'a', 'ぃ': 'i', 'ぅ': 'ɯ', 'ぇ': 'e', 'ぉ': 'o'}
_PALATAL = {'き': 'kʲ', 'ぎ': 'ɡʲ', 'し': 'ɕ', 'じ': 'dʑ', 'ち': 'tɕ', 'に': 'ɲ',
            'ひ': 'ç', 'び': 'bʲ', 'ぴ': 'pʲ', 'み': 'mʲ', 'り': 'ɾʲ', 'ぢ': 'dʑ'}
_LONG_OF = {'a': 'aː', 'i': 'iː', 'ɯ': 'ɨː', 'e': 'eː', 'o': 'oː'}
_BASE_OF_LONG = {'aː': 'a', 'iː': 'i', 'ɨː': 'ɯ', 'eː': 'e', 'oː': 'o'}


def kata_to_hira(tok: str) -> str:
    return "".join(_TO_HIRA.get(c, c) for c in tok)


def tokenize_mora(tok: str) -> list[str]:
    """平假名 token -> mora 列表（含小写拗音合体/促音/长音/拨音）。"""
    tok = kata_to_hira(tok)
    out = []
    i = 0
    while i < len(tok):
        c = tok[i]
        if c in _SMALL_VOWEL:
            if out:
                out[-1] += c
            else:
                out.append(c)
            i += 1
            continue
        if i + 1 < len(tok) and tok[i + 1] in _SMALL_VOWEL:
            out.append(tok[i:i + 2])
            i += 2
        else:
            out.append(c)
            i += 1
    return out


def _mora_phones(m: str) -> tuple[str, ...]:
    if m in KANA_PHONES:
        return KANA_PHONES[m]
    if len(m) == 2 and m[1] in _SMALL_VOWEL:
        base = m[0]
        v = _SMALL_VOWEL[m[1]]
        pal = _PALATAL.get(base)
        if pal:
            return (pal, v)
        if base in KANA_PHONES and len(KANA_PHONES[base]) >= 1 and KANA_PHONES[base][0] != 'cl':
            return (KANA_PHONES[base][0], v)
    raise KeyError(f"jaCappella 未知 mora: {m!r}")


def _vowel_of(phones) -> str | None:
    for p in reversed(phones):
        if p in _LONG_OF:
            return p
        if p in _LONG_OF.values():
            return p
        if p in ('a', 'i', 'ɯ', 'e', 'o'):
            return p
    return None


def _base_vowel(p: str | None):
    if p is None:
        return None
    return _BASE_OF_LONG.get(p, p)


def kana_token_to_units(token: str, prev_vowel: str | None = None) -> list[list[str]]:
    """歌词 token -> mora 单元列表，每个单元=phone token 列表（如 ['k','a']）。"""
    tok = kata_to_hira(token.strip())
    if not tok:
        return []
    units = []
    prev = _base_vowel(prev_vowel)
    for m in tokenize_mora(tok):
        if m == 'ー':
            lv = _LONG_OF.get(prev or 'a', 'aː')
            units.append([lv])
            continue
        ph = tuple(_mora_phones(m))
        # 長音化规则：おう/えい/ああ/いい/おお/うう（元音连写）
        if len(ph) == 1 and ph[0] in _LONG_OF and m in 'いあうお':
            if prev in ('o', 'e', 'a', 'i', 'ɯ') and m in {'o': 'う', 'e': 'い', 'a': 'あ', 'i': 'い', 'ɯ': 'う'}.get(prev, ''):
                # 例: こ+う -> oː ; か+あ -> aː ; う+う -> ɨː
                units.append([_LONG_OF[prev]])
                continue
        units.append(list(ph))
        v = _vowel_of(ph)
        if v:
            prev = _base_vowel(v)
    return units


# --------------------------- nonlexical scat ---------------------------
_SCAT_ONSET = {'b': 'b', 'p': 'p', 'm': 'm', 'f': 'ɸ', 'h': 'h', 'k': 'k', 'g': 'ɡ',
               's': 's', 'z': 'z', 't': 't', 'd': 'd', 'n': 'n', 'w': 'w', 'y': 'j',
               'l': 'ɾ', 'r': 'ɾ', 'j': 'dʑ', 'v': 'v', 'c': 'k'}
_SCAT_VOWEL = {'a': 'a', 'i': 'i', 'u': 'ɯ', 'e': 'e', 'o': 'o'}


def _scat_cv(tok: str):
    """解析单个 CV 音节（tok 小写，可能带 u/i 等），返回 phone list 或 None。"""
    if not tok:
        return None
    if tok in _SCAT_VOWEL:
        return [_SCAT_VOWEL[tok]]
    # onset clusters
    for onset in ('sh', 'ch', 'ts'):
        if tok.startswith(onset) and len(tok) > len(onset):
            head = {'sh': 'ɕ', 'ch': 'tɕ', 'ts': 'ts'}[onset]
            rest = tok[len(onset):]
            if len(rest) == 1 and rest in _SCAT_VOWEL:
                return [head, _SCAT_VOWEL[rest]]
    c, rest = tok[0], tok[1:]
    if c in _SCAT_ONSET and rest and all(x in _SCAT_VOWEL for x in rest):
        return [_SCAT_ONSET[c]] + [_SCAT_VOWEL[x] for x in rest]
    if c in _SCAT_ONSET and not rest:
        return [_SCAT_ONSET[c]]
    return None


def scat_token_to_units(token: str) -> list[list[str]]:
    """大写/罗马字非词汇音节的近似映射（无权威 phoneme 标注）。"""
    t = token.strip().rstrip('!').lower()
    special = {
        'ah': [['a']], 'oh': [['o']], 'uh': [['ɯ']], 'eh': [['e']], 'ey': [['e']],
        'ay': [['e']], 'yeah': [['j', 'a']], 'yea': [['j', 'e']], 'wow': [['w', 'a'], ['o']],
        'woh': [['w', 'o']], 'woo': [['w', 'oː']], 'oo': [['oː']], 'foo': [['ɸ', 'ɯ']],
        'wai': [['w', 'a'], ['i']], 'dm': [['d', 'ɯ', 'm']], 'ln': [['ɾ', 'ɯ', 'N']],
        'a': [['a']], 'o': [['o']], 'u': [['ɯ']],
    }
    if t in special:
        return special[t]
    # 尾部 coda m/n
    coda = None
    base = t
    if len(t) >= 2 and t[-1] in ('m', 'n'):
        # 但 CV 音节本身以 m/n 开头时，只有长度 > 2 才当 coda（如 bon/dun）
        if len(t) >= 3 or (len(t) == 2 and t[0] in _SCAT_VOWEL):
            coda = 'm' if t[-1] == 'm' else 'N'
            base = t[:-1]
    ph = _scat_cv(base)
    if ph is None:
        # 多音节余量（少见）：逐个字符尝试
        ph = []
        for ch in base:
            if ch in _SCAT_VOWEL:
                ph.append(_SCAT_VOWEL[ch])
            elif ch in _SCAT_ONSET:
                ph.append(_SCAT_ONSET[ch])
    if coda:
        ph.append(coda)
    if not ph:
        raise KeyError(f"jaCappella 未知 scat token: {token!r}")
    return [ph]


def lyric_to_units(token: str | None, prev_vowel: str | None = None) -> list[list[str]]:
    if not token:
        return []
    t = str(token).strip()
    if not t:
        return []
    if t.isascii():
        return scat_token_to_units(t)
    return kana_token_to_units(t, prev_vowel)


# ----------------------------- MusicXML -----------------------------
VOCAL_PARTS = ("lead_vocal", "soprano", "alto", "tenor", "bass")
_STEP_SEMI = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


def _load_xml(path):
    s = open(path, "r", encoding="utf-8").read()
    s = s.replace("encoding='utf8'", "encoding='UTF-8'").replace('encoding="utf8"', 'encoding="UTF-8"')
    return ET.fromstring(s)


def parse_musicxml(xml_path: str):
    """解析 *SVS.musicxml -> {part_name: (notes, total_sec)}。

    notes: ordered list (start_sec, end_sec, midi, lyric_or_None, tie_type_or_None)；
    拍速取文件首个 sound/@tempo（50 曲均只有一个固定 tempo）。
    """
    root = _load_xml(xml_path)
    tempo = 120.0
    snd = root.find(".//sound[@tempo]")
    if snd is not None and snd.get("tempo"):
        # MusicXML: sound/@tempo 才是四分音符 BPM；metronome per-minute 可能按八分音符计
        # （如 6/8 曲 per-minute=115 而 sound tempo=57.5）。有 sound tempo 时不得用 per-minute 覆盖。
        tempo = float(snd.get("tempo"))
    else:
        pm = root.find(".//metronome")
        if pm is not None:
            pm_text = pm.findtext("per-minute")
            bu = (pm.findtext("beat-unit") or "quarter").strip()
            if pm_text:
                scale = {"quarter": 1.0, "half": 0.5, "whole": 0.25,
                         "eighth": 2.0, "16th": 4.0}.get(bu, 1.0)
                tempo = float(pm_text) / scale
    names = {}
    for sp in root.findall("part-list/score-part"):
        nm = sp.findtext("part-name")
        names[sp.get("id")] = (nm or "").strip()
    out = OrderedDict()
    for part in root.findall("part"):
        pname = names.get(part.get("id"), part.get("id"))
        div = 1.0
        t = 0.0
        notes = []
        for m in part.findall("measure"):
            for attr in m.findall("attributes"):
                d = attr.findtext("divisions")
                if d:
                    div = float(d)
            for ch in list(m):
                if ch.tag == "sound" and ch.get("tempo"):
                    tempo = float(ch.get("tempo"))
                elif ch.tag == "direction":
                    # 仅在文件无全局 sound tempo 且 direction 的 beat-unit 是 quarter 时才采用
                    if root.find(".//sound[@tempo]") is None and ch.find(".//per-minute") is not None:
                        bu = (ch.findtext(".//beat-unit") or "quarter").strip()
                        if bu == "quarter":
                            tempo = float(ch.findtext(".//per-minute"))
                elif ch.tag == "note":
                    dur = float(ch.findtext("duration") or 0.0)
                    is_chord = ch.find("chord") is not None
                    is_rest = ch.find("rest") is not None
                    s = t
                    if not is_chord:
                        t += dur / div * 60.0 / tempo
                    e = t if not is_chord else s
                    if is_chord or is_rest:
                        continue
                    step = ch.findtext("pitch/step"); octv = ch.findtext("pitch/octave")
                    if not step or not octv:
                        continue
                    alt = ch.findtext("pitch/alter")
                    midi = 12 * (int(octv) + 1) + _STEP_SEMI[step] + int(float(alt or 0))
                    lyr = ch.findtext("lyric/text")
                    tie_el = ch.find("tie")
                    tie = tie_el.get("type") if tie_el is not None else None
                    notes.append((s, e, midi, lyr, tie))
                elif ch.tag == "backup":
                    t -= float(ch.findtext("duration") or 0.0) / div * 60.0 / tempo
                elif ch.tag == "forward":
                    t += float(ch.findtext("duration") or 0.0) / div * 60.0 / tempo
        out[pname] = (notes, t)
    return out


# ----------------------------- offset -----------------------------
def _f0_obs(wav_path, f0_hop_ms=10.0):
    import soundfile as sf
    from svs.utils.world_backend import get_world_backend
    pw = get_world_backend()
    y, sr = sf.read(wav_path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(1)
    f0, t = pw.dio(y, sr, frame_period=f0_hop_ms)
    f0 = pw.stonemask(y, f0, t, sr)
    obs = np.where(f0 > 0, 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0), np.nan)
    return obs, f0_hop_ms / 1000.0


def _match_obs(notes, obs, dt, offset):
    good = [n for n in notes if n[1] - n[0] >= 0.04]
    if not good:
        return 0.0, 0, 0
    mids = np.array([(a + b) * 0.5 for a, b, *_ in good], dtype=np.float64)
    pch = np.array([p for _, _, p, *_ in good], dtype=np.float64)
    idx = np.round((mids + offset) / dt).astype(int)
    ok = (idx >= 0) & (idx < len(obs))
    v = obs[idx[ok]]; pp = pch[ok]
    m = np.isfinite(v)
    if m.sum() == 0:
        return 0.0, 0, len(good)
    hit = (np.abs(v[m] - pp[m]) <= 1.0).sum()
    msum = int(m.sum())
    return (float(hit) / msum if msum else 0.0), msum, len(good)


def score_pitch_match(xml_path: str, part_name: str, wav_path: str, offset: float,
                      f0_hop_ms: float = 10.0):
    """指定声部在固定偏移下的音符中点 F0 命中率（±1 半音，仅统计有声帧）。

    返回 (voiced_match, voiced_n, total_n)；voiced_n=0 表示 pyworld 未检出音高。
    低音/气声分轨的 F0 检出率可能偏低（voiced_n/total_n <1），但命中只在检出帧上算。
    """
    parts = parse_musicxml(xml_path)
    notes = parts.get(part_name, ([], 0))[0]
    if not notes:
        return 0.0, 0, 0
    obs, dt = _f0_obs(wav_path, f0_hop_ms)
    return _match_obs(notes, obs, dt, float(offset))


def estimate_score_offset(xml_path: str, lead_wav: str, part: str = "lead_vocal",
                          f0_hop_ms: float = 10.0):
    """用 lead_vocal F0 与乐谱音高中点匹配估计整曲常数偏移（秒）与命中率。"""
    import soundfile as sf
    try:
        from svs.utils.world_backend import get_world_backend
        pw = get_world_backend()
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"[jaCappella] 偏移估计需要 WORLD 后端: {exc}")
    parts = parse_musicxml(xml_path)
    notes = parts.get(part, ([], 0))[0]
    if not notes:
        return 0.0, 0.0, 0
    y, sr = sf.read(lead_wav, dtype="float64")
    if y.ndim > 1:
        y = y.mean(1)
    f0, t = pw.dio(y, sr, frame_period=f0_hop_ms)
    f0 = pw.stonemask(y, f0, t, sr)
    obs = np.where(f0 > 0, 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0), np.nan)
    good = [n for n in notes if n[1] - n[0] >= 0.04]
    if not good:
        return 0.0, 0.0, 0
    mids = np.array([(a + b) * 0.5 for a, b, *_ in good], dtype=np.float64)
    pch = np.array([p for _, _, p, *_ in good], dtype=np.float64)
    dt = f0_hop_ms / 1000.0
    n = len(obs)

    def score_at(off):
        idx = np.round((mids + off) / dt).astype(int)
        ok = (idx >= 0) & (idx < n)
        v = obs[idx[ok]]
        pp = pch[ok]
        m = np.isfinite(v)
        if m.sum() == 0:
            return 0.0
        hit = (np.abs(v[m] - pp[m]) <= 1.0).sum()
        return float(hit) / len(pp)

    best_off, best_sc = 0.0, -1.0
    for off in np.arange(-1.0, 9.01, 0.02):
        sc = score_at(off)
        if sc > best_sc:
            best_sc, best_off = sc, float(off)
    for off in np.arange(best_off - 0.06, best_off + 0.061, 0.005):
        sc = score_at(off)
        if sc > best_sc:
            best_sc, best_off = sc, float(off)
    return round(best_off, 3), round(best_sc, 4), len(good)


# ----------------------------- build arrays -----------------------------
def _split_unit_durations(unit: list[str], dur: float):
    """一个 mora/音节内多个 phone 的时长拆分（总和=dur）。"""
    n = len(unit)
    if n == 1:
        return [dur]
    if n == 2:
        c = float(np.clip(0.33 * dur, 0.02, 0.07))
        c = min(c, dur * 0.75)
        return [c, dur - c]
    if n == 3:
        # C V Coda（如 scat TUM/DUN）
        return [dur * 0.25, dur * 0.55, dur * 0.20]
    return [dur / n] * n


def build_part_arrays(xml_path: str, part_name: str, offset: float, wav_duration: float,
                      phone_map=None):
    """按乐谱+偏移+歌词生成整段 align arrays（含首尾/间隙 PAU 补齐）。

    返回 (ids, durs_frames50, pitches, warns, info)
    """
    from svs.data.phone_map import load_phone_map
    pm = phone_map or load_phone_map()
    parts = parse_musicxml(xml_path)
    if part_name not in parts:
        raise SystemExit(f"[jaCappella] 无 part {part_name}: {xml_path}")
    notes = parts[part_name][0]
    PAU = phone_id("PAU", pm)
    units = []  # [id, dur_sec, pitch]

    def add(pid, d, p):
        if d <= 1e-4:
            return
        if units and units[-1][0] == pid and (pid in REST_IDS or units[-1][2] == p):
            units[-1][1] += d
            return
        units.append([pid, d, float(p)])

    cur = 0.0
    last_vowel = None
    last_pitch = 0.0
    warns = []
    n_lyr = 0
    for (s0, e0, midi, lyr, tie) in notes:
        s = max(0.0, s0 + offset)
        e = min(float(wav_duration), e0 + offset)
        if e - s <= 0.004:
            continue
        if s > cur + 1e-4:
            add(PAU, s - cur, 0.0)
            cur = s
        elif s < cur - 1e-4:
            if cur >= e - 1e-4:
                continue
            warns.append(f"{part_name}: 音符重叠裁切 {s0:.2f}s")
            s = cur
        nd = e - s
        tok = (lyr or "").strip()
        try:
            if tok:
                u = lyric_to_units(tok, last_vowel)
                n_lyr += 1
            else:
                # 连音/延音：延续上一元音；无上下文时用 a
                lv = last_vowel or 'a'
                u = ([lv] if lv in _LONG_OF.values() else [_LONG_OF.get(_base_vowel(lv), lv)])
                # 标量续音按单单元处理
                u = [list(x) if isinstance(x, (list, tuple)) else [x] for x in u]
        except Exception as exc:
            raise SystemExit(f"[jaCappella] {os.path.basename(xml_path)} {part_name} "
                             f"歌词 {lyr!r} 映射失败: {exc}")
        if not u:
            # 纯长音标记等：延续上一元音
            lv = last_vowel or 'a'
            u = [[_LONG_OF.get(_base_vowel(lv), lv)]]
        # 更新 last_vowel：取该 token 最后一个元音
        if tok:
            for un in u:
                vv = _vowel_of(un)
                if vv:
                    last_vowel = _base_vowel(vv)
        # 分配：mora/unit 等分，再在 unit 内拆辅音/元音
        share = nd / max(1, len(u))
        for un in u:
            try:
                ids_u = [phone_id(p, pm) for p in un]
            except KeyError as exc:
                raise SystemExit(f"[jaCappella] {os.path.basename(xml_path)} {part_name} "
                                 f"未知音素 {un!r}: {exc}")
            parts_d = _split_unit_durations(un, share)
            for pid, d in zip(ids_u, parts_d):
                p = 0.0 if pid in REST_IDS else float(midi)
                add(pid, d, p)
        cur = e
    if cur < float(wav_duration) - 1e-4:
        add(PAU, float(wav_duration) - cur, 0.0)
    if not units:
        raise SystemExit(f"[jaCappella] 空输出: {xml_path} {part_name}")
    ids = np.asarray([u[0] for u in units], dtype=np.int64)
    durs_s = np.asarray([u[1] for u in units], dtype=np.float64)
    pitches = np.asarray([u[2] for u in units], dtype=np.float32)
    # 首尾 PAU 时长与整曲对齐的误差
    tot = durs_s.sum()
    if abs(tot - wav_duration) > 0.05:
        warns.append(f"duration mismatch sum={tot:.3f} wav={wav_duration:.3f}")
    return ids, (durs_s * ALIGN_FPS).astype(np.float32), pitches, warns, {
        "n_notes": len(notes), "n_lyrics": n_lyr, "total_sec": float(tot)}
