"""Exact panel-pair events, changing verification size, and retrospective directional checks."""
from layout import ROOT
from layout import OUT
import numpy as np
from math import comb
import csv
import pandas as pd
out = OUT / 'diagnostics'
out.mkdir(exist_ok=True)


def dist(c, neg, pos):
    n = len(c)
    thresholds = np.sort(c)[27:, None]
    p = np.array([comb(j - 1, 27) / comb(n, 28) for j in range(28, n + 1)])
    assert abs(p.sum() - 1) < 1e-12
    return (p, (neg > thresholds).sum(1), (pos > thresholds).sum(1))


def pair(a, b, npos):
    mass = np.outer(a[0], b[0])
    f = a[1][:, None] - b[1][None, :]
    t = a[2][:, None] - b[2][None, :]
    loss = t * 100 < -2 * npos
    assert not ((f > 0) & loss).any()
    no_fp = (a[1][:, None] == 0) & (b[1][None, :] == 0)
    return [100 * mass[event].sum() for event in (loss, f == 0, (f == 0) & loss, (f < 0) & loss, no_fp,
        no_fp & loss)]


def main(root):
    out = []
    for path in sorted((root / 'jobs').glob('*.npz')):
        g, model, draw = path.stem.split('_')
        with np.load(path, allow_pickle=False) as z:
            ints = []
            for tag in ['greedy10_', 'matched10_']:
                neg = z[tag + 'normal']
                pos = z[tag + 'defect']
                d = {key: dist(z[tag + field], neg, pos) for key, field in zip('IER', ['outside', 'excluded',
                    'inside'])}
                rates = {k: 100 * p @ fp / len(neg) for k, (p, fp, tp) in d.items()}
                ints.append([rates['R'] - rates[a] for a in 'EI'])
                if tag == 'greedy10_':
                    extra = sum([pair(d[a], d[b], len(pos)) for a, b in ('EI', 'II', 'EE')], [])
            out.append([g, model, draw, len(neg), len(pos), *np.subtract(*ints), *extra])
    assert len(out) == 100
    names = ['group', 'model', 'draw', 'nneg', 'npos', 'delta', 'delta_out'] + [a + '_' + e for a in ['EI',
        'II', 'EE'] for e in ['loss', 'same', 'same_loss', 'lower_loss', 'zero', 'zero_loss']]
    with open(OUT / 'diagnostics/joint.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerows([names, *out])
main(ROOT)


def distribution(c, n, d):
    # A scalar score can have several ranks. Keeping all ranks preserves tie mass.
    x = np.sort(c)[27:]
    w = np.array([comb(j - 1, 27) / comb(len(c), 28) for j in range(28, len(c) + 1)])
    return (w, (n[:, None] > x).sum(axis=0), (d[:, None] > x).sum(axis=0))


def audit(target):
    target.mkdir(exist_ok=True, parents=True)
    lines = []
    files = sorted((ROOT / 'jobs').glob('*.npz'))
    assert len(files) == 100
    for file in files:
        group, enc, draw = file.stem.split('_')
        with np.load(file, allow_pickle=False) as z:
            n = z['greedy10_normal']
            d = z['greedy10_defect']
            dist = {k: distribution(z['greedy10_' + lab], n, d) for k, lab in [('E', 'excluded'), ('I',
                'outside')]}
            for pair in ['EI', 'EE', 'II']:
                w1, f1, t1 = dist[pair[0]]
                w2, f2, t2 = dist[pair[1]]
                mass = np.outer(w1, w2)
                diff = np.abs(f1[:, None] - f2)
                loss = 100 * (t1[:, None] - t2) < -2 * len(d)
                W = np.bincount(diff.ravel(), weights=mass.ravel(), minlength=len(n) + 1)
                L = np.bincount(diff.ravel(), weights=(mass * loss).ravel(), minlength=len(n) + 1)
                for size in range(1, len(n) + 1):
                    p = np.array([comb(len(n) - i, size) / comb(len(n), size) for i in range(len(n) + 1)])
                    lines.append((group, enc, int(draw), len(n), pair, size, 100 * L.sum(), 100 * (W @ p),
                        100 * (L @ p)))
    df = pd.DataFrame(lines, columns=['group', 'model', 'draw', 'nneg', 'pair', 'r', 'loss', 'same', 'joint'])
    base = pd.read_csv(out / 'joint.csv').set_index(['group', 'model', 'draw']).sort_index()
    for pair, ds in df.groupby('pair'):
        dd = ds[ds.r == ds.nneg].set_index(['group', 'model', 'draw']).sort_index()
        np.testing.assert_allclose(dd[['loss', 'same', 'joint']].to_numpy(),
            base[[pair + '_' + v for v in ('loss', 'same', 'same_loss')]].to_numpy(), atol=1e-08, rtol=0)
        assert (ds.groupby(['group', 'model', 'draw']).joint.diff().dropna() <= 1e-08).all()
    summaries = []
    for minimum in [1, 11, 15, 20]:
        s = df[df.nneg >= minimum]
        for i in [*range(1, minimum + 1), 'all']:
            t = s[s.r == s.nneg] if i == 'all' else s[s.r == i]
            for pair, tm in t.groupby('pair'):
                loss, same, joint = tm[['loss', 'same', 'joint']].mean()
                summaries.append([minimum, tm.group.nunique(), pair, i, loss, same, joint, 100 * joint / loss,
                    100 * joint / same])
    summary = pd.DataFrame(summaries, columns=['min_n', 'groups', 'pair', 'r', 'loss', 'same', 'joint',
        'same_given_loss', 'loss_given_same'])
    for name, data in [('visibility', df), ('visibility_summary', summary)]:
        data.to_csv(target / (name + '.csv'), index=False, float_format='%.10f')
audit(out)
a = ROOT


def eq(x, y):
    np.testing.assert_allclose(x, y, atol=1e-07, rtol=0)


def save(v, n):
    v.to_csv(out / (n + '.csv'), float_format='%.10f', index=False)


def cdf_max(v, n, d):
    # Finite-population CDF jumps at distinct scores. Ties handled jointly.
    t, f = np.unique(v, return_counts=True)
    w = np.diff([0.0] + [comb(int(c), 28) / comb(len(v), 28) for c in np.cumsum(f)])
    z = w > 0.0
    return (w[z], (n[None, :] > t[z, None]).sum(1), (d[None, :] > t[z, None]).sum(1))


def risk(v, q):
    return 100 * np.array([comb(int((v < score).sum()), 28) / comb(len(v), 28) for score in q])


def prob(w, x):
    return 100 * w[x].sum()


def mean(d):
    return d.mean(numeric_only=True)
details = []
cases = []
primary = []
indiv = []
reports = []
for f in sorted((a / 'jobs').glob('*.npz')):
    g, enc, s = f.stem.split('_')
    s = int(s)
    rec = dict(group=g, enc=enc, draw=s, era='old' if s <= 2 else 'new')
    with np.load(f, allow_pickle=False) as z:
        gr, mt = [np.bincount(z[key + '_idx'] // 784, minlength=128) for key in ['greedy10', 'matched10']]
        np.testing.assert_array_equal(gr, mt)
        assert min(gr) > 0
        cts = {}
        for selector in ['greedy10', 'matched10']:
            q, d = [z[selector + '_' + k] for k in ['normal', 'defect']]
            pools = {k: z[selector + '_' + v] for k, v in [('I', 'outside'), ('E', 'excluded'), ('R',
                'inside')]}
            h = {k: cdf_max(v, q, d) for k, v in pools.items()}
            rates = {k: risk(v, q) for k, v in pools.items()}
            cts[selector] = rates['R'] - rates['E']
            for k, v in h.items():
                eq(100 * (v[0] @ v[1]) / len(q), rates[k].mean())
            if selector == 'greedy10':
                assert np.all(d > pools['R'].max())
                rec['recall_pp'] = np.mean(risk(pools['E'], d) - risk(pools['I'], d))
                rec['E_I_FPR_pp'] = np.mean(rates['E'] - rates['I'])
            for label in ['EI', 'II', 'EE']:
                w1, n1, d1 = h[label[0]]
                w2, n2, d2 = h[label[1]]
                w = np.outer(w1, w2)
                dn = n1[:, None] - n2
                dd = d1[:, None] - d2
                same = dn == 0
                zero = same & (n2 == 0)
                assert not ((dd < 0) & (dn > 0)).any()
                for tol in [0, 1, 2, 5, 10, 20]:
                    loss = 100 * dd < -tol * len(d)
                    gain = 100 * dd > tol * len(d)
                    row = dict(group=g, enc=enc, draw=s, selector=selector, comparison=label, tol_pp=tol,
                        n=len(q), npos=len(d), same=prob(w, same), zero=prob(w, zero), loss=prob(w, loss),
                        gain=prob(w, gain), hidden_loss=prob(w, loss & same), hidden_gain=prob(w, gain & same),
                        hidden_loss_zero=prob(w, loss & zero), hidden_gain_zero=prob(w, gain & zero))
                    details.append(row)
                    if selector == 'greedy10' and label == 'EI' and (tol == 2):
                        for size in [1, 5, 10, 11, 20, len(q)]:
                            if size > len(q):
                                continue
                            # Sequential hypergeometric probability of failing to sample a changed normal.
                            u = np.arange(len(q) + 1)
                            p = np.prod([np.maximum(len(q) - u - j, 0) / (len(q) - j) for j in range(size)],
                                axis=0)
                            cases.append(dict(group=g, enc=enc, draw=s, n=len(q), size=size, loss=row['loss'],
                                joint=100 * (w * p[np.abs(dn)] * loss).sum()))
        effect = cts['greedy10'] - cts['matched10']
        rec['delta'] = effect.mean()
        primary.append(rec)
        indiv.extend([dict(group=g, enc=enc, draw=s, idx=i, delta=x) for i, x in enumerate(effect)])
assert len(primary) == 100
p = pd.DataFrame(primary)
ref = pd.read_csv(OUT / 's5/settings.csv').sort_values(['group', 'enc', 'seed'])
eq(p[['delta', 'E_I_FPR_pp', 'recall_pp']].to_numpy(), ref[['fpr_pp_interaction', 'fpr_pp_E-I0',
    'recall_pp_E-I0']].to_numpy())
# Rebuild paired uncertainty, retaining the locked seed and identity order.
im = pd.DataFrame(indiv).groupby(['group', 'idx']).delta.mean().reset_index()
rng = np.random.default_rng(52107)
boot = np.zeros(10000)
for g, data in im.groupby('group'):
    n = len(data)
    boot += rng.multinomial(n, [1 / n] * n, size=10000) @ data.delta.to_numpy() / n / 10
gp = im.groupby('group').delta.mean().to_numpy()
gb = gp[rng.integers(10, size=(10000, 10))].mean(1)
quant = lambda x: np.quantile(x, [0.025, 0.975])
eq([gp.mean(), *quant(boot), *quant(gb)], pd.read_csv(OUT / 's5/uncertainty.csv').iloc[0, 3:8].to_numpy(float))
full = pd.DataFrame(details)
core = full.query("selector=='greedy10' and tol_pp==2")
v = pd.read_csv(out / 'joint.csv').sort_values(['group', 'model', 'draw'])
for k, t in core.groupby('comparison'):
    eq(t[['same', 'loss', 'hidden_loss', 'hidden_loss_zero']].to_numpy(), v[[k + '_' + col for col in ['same',
        'loss', 'same_loss', 'zero_loss']]].to_numpy())
vs = pd.DataFrame(cases).drop_duplicates()
sv = pd.read_csv(out / 'visibility_summary.csv').query("pair=='EI' and min_n in [11,20]")
for row in sv.itertuples():
    if row.r not in ['1', '5', '10', '11', '20', 'all']:
        continue
    z = vs[vs.n >= row.min_n]
    z = z[z['size'] == z.n] if row.r == 'all' else z[z['size'] == int(row.r)]
    eq([z.joint.mean(), 100 * z.joint.mean() / z.loss.mean()], [row.joint, row.same_given_loss])
era = p.groupby(['era', 'enc'])[['delta', 'E_I_FPR_pp', 'recall_pp']].mean().reset_index()
save(era, 'era')
summ = []
for filt, sub in [('All', full), ('At least 11', full[full.n >= 11]), ('At least 20', full[full.n >= 20])]:
    for (sel, pair, tol), x in sub.groupby(['selector', 'comparison', 'tol_pp']):
        a0 = mean(x)
        summ.append(dict(subset=filt, selector=sel, comparison=pair, tolerance_pp=tol, settings=len(x),
            **{k: a0[k] for k in ['same', 'loss', 'gain', 'hidden_loss', 'hidden_gain', 'hidden_loss_zero',
            'hidden_gain_zero']}, hidden_both=a0.hidden_loss + a0.hidden_gain,
            loss_given_same=100 * a0.hidden_loss / a0.same, gain_given_same=100 * a0.hidden_gain / a0.same,
            large_either_given_same=100 * (a0.hidden_loss + a0.hidden_gain) / a0.same,
            same_given_loss=100 * a0.hidden_loss / a0.loss,
            zero_fraction_hidden_loss=100 * a0.hidden_loss_zero / a0.hidden_loss))
summary = pd.DataFrame(summ)
save(summary, 'direction_and_margin')
# Empirical ten-group bootstrap as sensitivity to case mix only.
x = core.groupby(['group', 'comparison'])[['hidden_loss', 'hidden_gain', 'same', 'loss',
    'gain']].mean().unstack()
t = x.xs('EI', axis=1, level=1).copy()
for comparison in ['EE', 'II']:
    t['excess_vs_' + comparison] = t.hidden_loss - x['hidden_loss', comparison]
t['net'] = t.hidden_loss - t.hidden_gain
t['either'] = t.hidden_loss + t.hidden_gain
t['mean_within_offset'] = t.hidden_loss - 0.5 * (x['hidden_loss', 'EE'] + x['hidden_loss', 'II'])
save(t.reset_index(), 'by_group')
ix = np.random.default_rng(20261226).integers(0, 10, size=(100000, 10))
rows = []
for col, w in t.items():
    v = w.to_numpy()
    lo, hi = quant(v[ix].mean(1))
    rows.append(dict(contrast=col, point=v.mean(), low=lo, high=hi, positive_groups=sum(v > 1e-09),
        drop_min=((v.sum() - v) / 9).min(), drop_max=((v.sum() - v) / 9).max()))
iv = pd.DataFrame(rows)
save(iv, 'conditional_group_diagnostics')
print('Independent maximum CDF and rank enumeration agree on panel events.')
