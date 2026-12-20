import json, numpy as np, collections

rows = [json.loads(l) for l in open('outputs/ablation_r3/micro/features_manifest.jsonl', encoding='utf-8') if l.strip()]
tot = 0
zero_pitch_voiced = 0
bad = 0
pie = collections.defaultdict(float)
cnt = collections.Counter()
for r in rows:
    d = np.load(r['feature_path'])
    phn = d['phn_id']
    dur = d['phn_dur'].astype(float)
    if str(d['dur_unit']) == 'ms':
        df = dur / 5.0
    else:
        df = dur
    T = len(d['f0'])
    p = np.zeros(T, dtype=np.float32)
    pos = 0.0
    for pid, di, pi in zip(phn, df, d['note_pitch']):
        a = int(round(pos))
        b = int(round(pos + di))
        if b > a:
            p[a:b] = pi
        pos += di
    f0 = d['f0'][:T]
    v = f0 > 0
    both = v & (p > 0)
    miss = v & (p <= 0)
    tot += T
    zero_pitch_voiced += int(miss.sum())
    if both.sum() > 0:
        g = 69 + 12 * np.log2(np.maximum(f0[both], 1e-6) / 440.0)
        e = ((g - p[both]) / 12.0) ** 2
        pie[r.get('source')] += float(e.sum())
        cnt[r.get('source')] += len(e)
        bad += int((np.abs(g - p[both]) > 1).sum())
print('total frames', tot, 'gt voiced but pitch0', zero_pitch_voiced, zero_pitch_voiced / max(1, tot))
for s in pie:
    print(s, 'mse_oct', pie[s] / cnt[s], 'n', cnt[s], 'bad frac', bad / max(1, sum(cnt.values())))
r = rows[0]
d = np.load(r['feature_path'])
print(r['id'], r.get('source'), r['track_id'], 'L', len(d['phn_id']))
print('pitch unique', np.unique(d['note_pitch'])[:20], 'f0 median', float(np.median(d['f0'][d['f0'] > 0])), 'sumdur_ms', float(d['phn_dur'].sum()), 'T', len(d['f0']))
