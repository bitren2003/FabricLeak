"""Panel size, reuse with earlier queries and the exact second-largest threshold."""
from layout import ROOT
from layout import OUT
from math import comb
from functools import lru_cache
import pandas as pd
import numpy as np
out = OUT / 'diagnostics'
out.mkdir(exist_ok=True)
dest = out
a = ROOT


def read(file):
    return pd.read_csv(a / file, float_precision='round_trip')
old = read('Data/S3_scores.csv').query("group!='D' and arm==0 and method in ('greedy10','matched10')")
idtable = read('ref/queries.csv')
banks = read('ref/banks.csv')
h = read('ref/holdout.csv')
mft = read('ref/stitch_groups.csv')
assert not set(idtable.sha) & set(h.sha)


@lru_cache(None)
def lut(n, k):
    return np.array([comb(m, k) / comb(n, k) for m in range(n + 1)])


def chance(scores, tests, k):
    return lut(len(scores), k)[np.searchsorted(np.sort(scores), tests, side='left')]
methods = {'g': 'greedy10', 'm': 'matched10'}
rows = []
rr = []
sr = []
size = []
oldh = []
for p in sorted((a / 'jobs').glob('*.npz')):
    g, e, s = p.stem.split('_')
    s = int(s)
    oldq = idtable[idtable.group == g]
    test0 = set(oldq[oldq.defect == 0].sha)
    assert len(test0) == 28
    hist = h[h.group == g].sort_values('sha').reset_index(drop=True)
    safe = mft.loc[(mft.fabric == g) & (mft.split != 'test') & (mft.mask_conflict == 0) & (mft.positive == 0),
        'pixel_hash']
    assert not set(safe) - set(mft[mft.split == 'test'].pixel_hash) & (test0 | set(hist.sha))
    if s < 3:
        assert not set(banks.query('group==@g and seed==@s and arm==0').iloc[0].ids.split()) & (test0 | set(hist.sha))
    with np.load(p, allow_pickle=False) as z:
        row = dict(group=g, enc=e, seed=s)
        for short, m in methods.items():
            get = lambda n: z[m + '_' + n]
            tests = get('normal')
            defects = get('defect')
            arr = {'I': get('outside'), 'R': get('inside'), 'E': get('excluded')}
            for prot, pool in arr.items():
                row[short + prot] = 100 * chance(pool, tests, 28).mean()
                row[short + 'rec' + prot] = 100 * chance(pool, defects, 28).mean()
                if prot != 'I':
                    v = arr['I'][:, None] - pool[None, :]
                    row[short + 'outside_above_' + prot] = 100 * ((v > 0) + 0.5 * (v == 0)).mean()
            if s < 3:
                o = old.loc[(old.group == g) & (old.enc == e) & (old.seed == s) & (old.method == m)].sort_values('q')
                assert len(o) == len(defects) + 28 and (not o.in_bank.any())
                np.testing.assert_array_equal(o.defect.to_numpy(), oldq.defect.to_numpy())
                np.testing.assert_array_equal(o.loc[o.defect == 1, 'score'].to_numpy(np.float32), defects)
                earlier = o.loc[o.defect == 0, 'score'].to_numpy(np.float32)
                for which, vec in [('S4_163', tests), ('S3_280', earlier), ('Combined443', np.r_[earlier,
                    tests])]:
                    for prot, pool in arr.items():
                        oldh.append([g, e, s, which, short + prot, len(vec), 100 * chance(pool, vec,
                            28).mean()])
        row['delta'] = row['gR'] - row['gE'] - (row['mR'] - row['mE'])
        rows.append(row)
        for n in [4, 8, 14, 21, 28, 32, 64, 128]:
            tmp = dict(group=g, enc=e, seed=s, n=n)
            for short, m in methods.items():
                for code, po in [('I', 'outside'), ('R', 'inside'), ('E', 'excluded')]:
                    b = z[m + '_' + po]
                    for role in ['normal', 'defect']:
                        tmp[short + code + '_' + role] = 100 * chance(b, z[m + '_' + role],
                            n).mean() if len(b) >= n and (code != 'I' or n <= 28) else np.nan
            tmp['delta'] = tmp['gR_normal'] - tmp['gE_normal'] - tmp['mR_normal'] + tmp['mE_normal']
            size.append(tmp)
        for l in ['greedy10', 'matched10']:
            w = z[l + '_normal']
            for k in [0, 1, 7, 14, 21, 24, 27, 28]:
                for protocol, name in [('R', 'inside'), ('E', 'excluded')]:
                    v = chance(z[l + '_' + name], w, k) * chance(z[l + '_outside'], w, 28 - k)
                    rr.append([g, e, s, l, k, protocol, v.mean() * 100])
                    if k == 28:
                        for ident, r in zip(hist.id, v):
                            sr.append([g, e, s, l, ident, protocol, r * 100])


def save(d, name):
    d.to_csv(dest / (name + '.csv'), index=False, float_format='%.9f')
d = pd.DataFrame(rows)
save(d, 'fixed')
agg = pd.DataFrame(oldh, columns=['group', 'enc', 'seed', 'subset', 'method', 'n', 'fpr']).pivot(index=['group',
    'enc', 'seed', 'subset', 'n'], columns='method', values='fpr').reset_index()
agg['delta'] = agg.gR - agg.gE - agg.mR + agg.mE
save(agg, 'previous_normals')
size = pd.DataFrame(size)
save(size, 'size_detail')
av = size.groupby('n').mean(numeric_only=True).drop(columns='seed').reset_index()
save(av, 'size')
v = pd.DataFrame(rr, columns=['group', 'enc', 'seed', 'method', 'k', 'protocol', 'fpr'])
ref = pd.read_csv(OUT / 's5/curve.csv').query('scope=="overall" and rule=="max"')
w = v.groupby(['method', 'k', 'protocol']).fpr.mean().reset_index().merge(ref[['method', 'k', 'protocol',
    'fpr_pct']])
np.testing.assert_allclose(w.fpr, w.fpr_pct, atol=1e-08)
r = pd.DataFrame(sr, columns=['group', 'enc', 'seed', 'method', 'id', 'protocol', 'p'])
byid = r.groupby(['group', 'id', 'method', 'protocol']).p.mean().unstack(['method', 'protocol'])
byid.columns = ['_'.join(k) for k in byid.columns]
byid['delta'] = byid.greedy10_R - byid.greedy10_E - byid.matched10_R + byid.matched10_E
save(byid.reset_index(), 'heldout_id')
assert len(byid) == 163 and len(w) == 32 and (len(agg) == 180)


@lru_cache(None)
def coef(n, r):
    return np.array([[comb(j, r) / comb(n, r), (n - j) * comb(j, r - 1) / comb(n,
        r) if r > 0 else 0.0] for j in range(n + 1)])


def counts(candidates, queries, r):
    return coef(len(candidates), r)[np.searchsorted(np.sort(candidates), queries, side='left')].T


def exact(inpool, outside, queries, k):
    a, b = counts(inpool, queries, k)
    c, d = counts(outside, queries, 28 - k)
    return 100 * np.mean(a * c + b * c + a * d)
rows = []
for f in sorted((ROOT / 'jobs').glob('*.npz')):
    g, e, s = f.stem.split('_')
    with np.load(f, allow_pickle=False) as z:
        for k in [0, 1, 7, 14, 21, 24, 27, 28]:
            for method in ['greedy10', 'matched10']:
                for prot, pool in [('E', 'excluded'), ('R', 'inside')]:
                    r = dict(group=g, encoder=e, seed=s, k=k, method=method, protocol=prot)
                    for metric, q in [('fpr', 'normal'), ('recall', 'defect')]:
                        r[metric + '_exact_pct'] = exact(z[method + '_' + pool], z[method + '_outside'],
                            z[method + '_' + q], k)
                    rows.append(r)
a = pd.DataFrame(rows)
a.to_csv(out / 'q95_settings.csv', index=False)
b = a.groupby(['k', 'method', 'protocol'])[['fpr_exact_pct', 'recall_exact_pct']].mean().reset_index()
b = b.merge(pd.read_csv(OUT / 's5/curve.csv').query("rule=='q95'")[['method', 'protocol', 'k', 'fpr_pct',
    'recall_pct']], on=['k', 'method', 'protocol'], validate='one_to_one')
for m in ['fpr', 'recall']:
    b[m + '_MC_minus_exact_pp'] = b[m + '_pct'] - b[m + '_exact_pct']
w = b.pivot(index='k', columns=['method', 'protocol'], values='fpr_exact_pct')
d = w['greedy10', 'R'] - w['greedy10', 'E'] - w['matched10', 'R'] + w['matched10', 'E']
assert np.allclose(d[0], 0.0)
c = pd.read_csv(OUT / 's5/interaction.csv').query("rule=='q95'").set_index('k')[['fpr_pp']]
c['exact_fpr_interaction_pp'] = d
c['MC_minus_exact_pp'] = c.fpr_pp - d
c.to_csv(out / 'q95_interactions.csv')
b.to_csv(out / 'q95_rates.csv', index=False)
