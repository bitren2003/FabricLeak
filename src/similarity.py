"""Translation screen, candidate exposure, deletion envelopes and panel-eligibility stress test."""
from layout import ROOT
from layout import OUT
from itertools import product
from math import comb
import numpy as np
import pandas as pd
import layout
from stats import expected_max_alarm
base = ROOT
out = OUT / 'similarity'
out.mkdir()
groups = list(layout.G)


def save(x, name):
    x.to_csv(out / (name + '.csv'), index=False, encoding='utf-8-sig', float_format='%.10f')


def read(name):
    return pd.read_csv(name, encoding='utf-8-sig', float_precision='round_trip', keep_default_na=False)


def eq(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-07)
# Only image-derived scores determine these scenarios.
candidates = read(base / 'ref/candidates.csv')
assert len(candidates) == 815 and candidates.groupby('query').size().eq(5).all()
tab = candidates[candidates['corr'] > 0.90].sort_values(['group', 'query', 'source']).reset_index(drop=True)
assert len(tab) == 25 and tab['query'].nunique() == 17 and tab.source.nunique() == 23
cases = {'original': tab.iloc[:0], 'above_090': tab}
id0 = read(base / 'ref/holdout.csv').sort_values('sha')
assert len(id0) == 163 and id0.sha.nunique() == 163
manifest = read(base / 'ref/stitch_groups.csv').set_index('id')
assert (manifest.loc[list(set(tab['query']) | set(tab.source))].positive == 0).all()
for j in range(5):

    def present(row):
        fold = layout.fold(row['group'], j)
        assert manifest.loc[row['query'], 'pixel_hash'] in fold['normal']
        h = manifest.loc[row['source'], 'pixel_hash']
        assert h in fold['bank'] + fold['outside']
        return int(h in fold['bank'])
    tab['bank' + str(j)] = tab.apply(present, axis=1)
tab['bank_count'] = tab[['bank' + str(j) for j in range(5)]].sum(axis=1)
save(tab, 'image_candidates')
cases = {key: tab.loc[frame.index].copy() for key, frame in cases.items()}
exposure = []
for k, df in cases.items():
    for g in groups:
        x = df[df.group == g]
        h = x.groupby('query')[['bank' + str(j) for j in range(5)]].max().to_numpy()
        pool = len(layout.groups()[g]['safe'])
        exposure.append([k, g, len(x), x['query'].nunique(), x.source.nunique(), h.size, h.sum(), pool,
            pool - x.source.nunique()])
xp = pd.DataFrame(exposure, columns=['case', 'group', 'pairs', 'queries', 'sources', 'query_draws',
    'partner_inside', 'pool', 'hypothetical_pool_without_sources'])
save(xp, 'exposure')
# S4, the same original holdout, archived operating thresholds.
s4 = read(base / 'Data/S4_holdout.csv').query("method=='greedy10'").merge(id0[['sha', 'id']], on='sha',
    validate='m:1')
cuts = read(OUT / 'history/metrics.csv').query("method=='greedy10' and rule=='max'").copy()
cuts['arm'] = cuts.protocol.map(dict(independent=0, reused=1, excluded=1, rebuilt=2))
y = s4.merge(cuts, on=['group', 'enc', 'seed', 'arm', 'method'])
y['fp'] = 100 * (y.score > y.threshold)
chk = y.groupby(['group', 'enc', 'seed', 'protocol'])[['fp', 'fpr']].mean()
assert len(chk) == 240
eq(chk.fp, 100 * chk.fpr)
s4y = y.groupby(['id', 'protocol']).fp.mean().unstack().add_prefix('S4_')
s4y['S4_RminusI'] = s4y.S4_reused - s4y.S4_independent

# Per-image probabilities and exact independent panel-pair probabilities.

def dist(pool, n, d):
    t = np.sort(pool)[27:, None]
    w = np.array([comb(j - 1, 27) / comb(len(pool), 28) for j in range(28, len(pool) + 1)])
    eq(w.sum(), 1)
    return (w, (n > t).sum(1), (d > t).sum(1))
frames = []
events = []
for path in sorted((base / 'jobs').glob('*.npz')):
    g, e, j = path.stem.split('_')
    j = int(j)
    fold = layout.fold(g, j)
    h = id0[id0.group == g]
    assert list(h.sha) == fold['normal']
    ids = h.id.to_numpy()
    t = pd.DataFrame(dict(group=g, enc=e, draw=j, id=ids))
    with np.load(path, allow_pickle=False) as z:
        for key, m in [('g', 'greedy10'), ('m', 'matched10')]:
            q, r, ex, o = (z[m + '_' + w] for w in ['normal', 'inside', 'excluded', 'outside'])
            t[key + 'I'] = 100 * expected_max_alarm(r, o, q, 0)
            for k in [14, 24, 27, 28]:
                t[key + 'R' + str(k)] = 100 * expected_max_alarm(r, o, q, k)
                t[key + 'E' + str(k)] = 100 * expected_max_alarm(ex, o, q, k)
        for k in ('14', '24', '27', '28'):
            t['D' + k] = t['gR' + k] - t['gE' + k] - t['mR' + k] + t['mE' + k]
        t['EminusI'] = t.gE28 - t.gI
        t['R128'] = 100 * (z['greedy10_normal'] > z['greedy10_inside'].max())
        small = 100 * (z['small100_normal'] > z['small100_cal'].max())
        for l, m in [('full', 'greedy10'), ('equal', 'equal7840')]:
            t[l + '_budget_change'] = 100 * (z[m + '_normal'] > z[m + '_excluded'][fold['budget_idx']].max()) - small
        frames.append(t)
        d = z['greedy10_defect']
        for name, df in cases.items():
            n = z['greedy10_normal'][~np.isin(ids, df['query'])]
            dic = {p: dist(z['greedy10_' + u], n, d) for p, u in [('E', 'excluded'), ('I', 'outside')]}
            row = dict(case=name, group=g, enc=e, draw=j)
            for which in ['EI', 'II', 'EE']:
                pi, ni, di = dic[which[0]]
                pj, nj, dj = dic[which[1]]
                w = 100 * np.outer(pi, pj)
                loss = 100 * (di[:, None] - dj) < -2 * len(d)
                row[which + '_loss'] = w[loss].sum()
                row[which + '_joint'] = w[loss & (ni[:, None] == nj)].sum()
                row[which + '_zero'] = w[loss & (ni[:, None] == 0) & (nj == 0)].sum()
            events.append(row)
data = pd.concat(frames, ignore_index=True)
assert len(data) == 1630
joint = pd.DataFrame(events).groupby('case').mean(numeric_only=True).drop(columns='draw')
joint['same_among_losses'] = 100 * joint.EI_joint / joint.EI_loss
save(joint.reset_index(), 'joint')
v = data.groupby('id').mean(numeric_only=True).drop(columns='draw').join(s4y)
for var in ['enc', 'draw']:
    for level, df in data.groupby(var):
        v['D_' + str(level)] = df.groupby('id').D28.mean()
v = id0[['group', 'id']].set_index('id').join(v)
assert not v.isna().any().any()
cols = v.columns.drop('group')
save(v.reset_index(), 'per_image')

# Retain the original reference banks while excluding queries above a registration cutoff.
sim = candidates.groupby('query')['corr'].max()
z = v.reset_index()[['group', 'id', 'gI', 'gR28', 'gE28', 'mI', 'mR28', 'mE28']].copy()
assert set(z.id) == set(sim.index)
z.columns = ['group', 'id', 'greedy10_I', 'greedy10_R', 'greedy10_E', 'matched10_I', 'matched10_R', 'matched10_E']
z['delta'] = z.greedy10_R - z.greedy10_E - z.matched10_R + z.matched10_E
z['delta_out'] = z.greedy10_R - z.greedy10_I - z.matched10_R + z.matched10_I
z['EminusI'] = z.greedy10_E - z.greedy10_I
rows = []
for cutoff in [1, .95, .9, .85, .8]:
    sub = z[z.id.map(sim) <= cutoff]
    av = sub.groupby('group').mean(numeric_only=True)
    rows.append(dict(exclude_above=cutoff, nquery=len(sub), ngroup=len(av), **av.mean().to_dict()))
save(pd.DataFrame(rows), 'similar')



def ci(table):
    rng = np.random.default_rng(52107)
    image = 0.0
    group = []
    for g in groups:
        w = table[table.group == g].D28.to_numpy()
        group.append(w.mean())
        image += rng.multinomial(len(w), np.full(len(w), 1 / len(w)), size=10000) @ w / len(w) / 10
    gb = np.array(group)[rng.integers(10, size=(10000, 10))].mean(1)
    return dict(zip(['image_lo', 'image_hi', 'group_lo', 'group_hi'], np.quantile(image, [0.025,
        0.975]).tolist() + np.quantile(gb, [0.025, 0.975]).tolist()))
macro = []
gs = []
for case, df in cases.items():
    t = v[~v.index.isin(df['query'])]
    by = t.groupby('group').mean()
    assert len(by) == 10
    gb = by.copy()
    gb.insert(0, 'n', t.groupby('group').size())
    gb.insert(0, 'case', case)
    gs.append(gb.reset_index())
    macro.append(dict(case=case, n=len(t), **by.mean().to_dict(), **ci(t), image_weight=t.D28.mean(),
        omit_B=by.drop('B').D28.mean()))
gs = pd.concat(gs)
macro = pd.DataFrame(macro)
save(macro, 'scenarios')
save(gs, 'by_group')
u = read(OUT / 's5/uncertainty.csv').iloc[0]
eq(macro.loc[0, ['D28', 'image_lo', 'image_hi', 'group_lo', 'group_hi']].to_numpy(float), [u.macro_pp,
    u.image_low_pp, u.image_high_pp, u.group_low_pp, u.group_high_pp])
eq(macro.loc[0, 'S4_RminusI'], 66.13654419448031)
# Exhaust all 2^17 possible exclusions. Columns can attain their extrema on different lists.
x = sorted(set(tab['query']))
assert len(x) == 17
codes = np.arange(2 ** len(x), dtype=np.uint32)
agg = np.zeros((len(codes), len(cols)))
mins = []
for g in groups:
    sub = v[v.group == g][cols]
    z = sorted(set(sub.index) & set(x))
    rem = sub.drop(index=z)
    assert len(rem) > 0
    opt = np.array(list(product([0, 1], repeat=len(z))), float)
    values = (opt @ sub.loc[z].to_numpy() + rem.sum().to_numpy()) / (len(rem) + opt.sum(1)[:, None])
    mins.append([g, len(z), len(rem), values[:, cols.get_loc('D28')].min(), values[:,
        cols.get_loc('D28')].max()])
    idx = np.zeros(len(codes), int)
    for q in z:
        idx = idx * 2 + (codes >> x.index(q) & 1)
    agg += values[idx] / 10
mg = pd.DataFrame(mins, columns=['group', 'candidate_queries', 'min_remaining', 'D28_lo', 'D28_hi'])
save(mg, 'group_bounds')


def omitted(code):
    return ' '.join((q for i, q in enumerate(x) if not int(code) >> i & 1))
bounds = pd.DataFrame([dict(metric=k, minimum=z.min(), maximum=z.max(), omit_for_min=omitted(z.argmin()),
    omit_for_max=omitted(z.argmax())) for k, z in zip(cols, agg.T)])
save(bounds, 'bounds')
dd = pd.DataFrame(agg, columns=cols)
screen = (dd.D28 >= 10) & (dd.D_res > 0) & (dd.D_wide > 0) & ((mg.D28_lo > 0).sum() >= 7) & ((dd[['D_' + str(i) for i in range(5)]] > 0).sum(axis=1) >= 4)
assert screen.all() and mg.D28_lo.min() > 0
print('PASS. Fixed-score risk screen across', int(screen.sum()), 'of', len(codes), 'possible query lists.')
# Additional post hoc stress test. Exclude the associated sources from eligible
# panel membership on BOTH sides. Original memories and all query scores stay fixed.
# This cannot remove an image's influence on either memory.
pan = []
for f0 in sorted((base / 'jobs').glob('*.npz')):
    g, e, j = f0.stem.split('_')
    j = int(j)
    fold = layout.fold(g, j)
    ids = id0[id0.group == g].id.to_numpy()
    with np.load(f0, allow_pickle=False) as z:
        for scenario, df in cases.items():
            drop = set(manifest.loc[list(df.source), 'pixel_hash'])
            ib = ~np.isin(fold['bank'], list(drop))
            ob = ~np.isin(fold['outside'], list(drop))
            keep = ~np.isin(ids, df['query'])
            assert min(ib.sum(), ob.sum()) >= 28
            vec = dict(case=scenario, group=g, enc=e, draw=j, n_inside=ib.sum(), n_outside=ob.sum())
            for key, m in [('g', 'greedy10'), ('m', 'matched10')]:
                r = z[m + '_inside'][ib]
                ex = z[m + '_excluded'][ib]
                o = z[m + '_outside'][ob]
                for tag, q in [('FPR', z[m + '_normal'][keep]), ('Recall', z[m + '_defect'])]:
                    for proto, arr, k in [('I', r, 0), ('R', r, 28), ('E', ex, 28)]:
                        vec[key + proto + '_' + tag] = expected_max_alarm(arr, o, q, k).mean() * 100
                if key == 'g':
                    p1, n1, d1 = dist(ex, z[m + '_normal'][keep], z[m + '_defect'])
                    p2, n2, d2 = dist(o, z[m + '_normal'][keep], z[m + '_defect'])
                    loss = 100 * (d1[:, None] - d2) < -2 * len(z[m + '_defect'])
                    joint = loss & (n1[:, None] == n2)
                    vec['loss'] = 100 * np.outer(p1, p2)[loss].sum()
                    vec['joint'] = 100 * np.outer(p1, p2)[joint].sum()
            vec['D28'] = vec['gR_FPR'] - vec['gE_FPR'] - vec['mR_FPR'] + vec['mE_FPR']
            vec['EminusI_recall'] = vec['gE_Recall'] - vec['gI_Recall']
            pan.append(vec)
p = pd.DataFrame(pan)
save(p, 'panels_by_setting')
z = p.groupby('case', sort=False).mean(numeric_only=True).drop(columns=['draw', 'n_inside', 'n_outside'])
for enc in ['res', 'wide']:
    z['EIrecall_' + enc] = p[p.enc == enc].groupby('case').EminusI_recall.mean()
z['min_inside'] = p.groupby('case').n_inside.min()
z['min_outside'] = p.groupby('case').n_outside.min()
save(z.reset_index(), 'panels')
eq(z.loc['original', 'D28'], macro.loc[0, 'D28'])


def check(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-08)


def envelope(group_values):
    """Per-metric extrema at each total omission count, by min/max-plus convolution."""
    n_groups = len(group_values)
    num_metrics = group_values[0][0].shape[1]
    low = high = np.zeros((1, num_metrics))
    for values, candidate in group_values:
        ordered = np.sort(values[candidate], axis=0)
        n = len(ordered)
        denominator = len(values) - np.arange(n + 1)[:, None]
        if denominator[-1, 0] <= 0:
            raise ValueError('Removing every candidate would remove a whole group')
        # Different columns may select different queries. The group denominator is
        # fixed for each row, so remove the largest contributions to minimize.

        def reduced_mean(arr):
            prefix = np.vstack((np.zeros(num_metrics), arr.cumsum(axis=0)))
            return (values.sum(axis=0) - prefix) / denominator
        lo_g = reduced_mean(ordered[::-1])
        hi_g = reduced_mean(ordered)
        new_lo = np.full((len(low) + n, num_metrics), np.inf)
        new_hi = -new_lo
        for k in range(n + 1):
            s = slice(k, k + len(low))
            new_lo[s] = np.minimum(new_lo[s], low + lo_g[k])
            new_hi[s] = np.maximum(new_hi[s], high + hi_g[k])
        low, high = (new_lo, new_hi)
    return (low / n_groups, high / n_groups)


def verify_by_size():

    def read(tag):
        return pd.read_csv(out / (tag + '.csv'), encoding='utf-8-sig')
    data = read('per_image').set_index('id', verify_integrity=True)
    pairs = read('image_candidates')
    suspect = set(pairs['query'])
    if (len(data), len(pairs), len(suspect), data.group.nunique()) != (163, 25, 17, 10):
        raise ValueError('Invalid audit manifest')
    ref = read('bounds').set_index('metric')
    rules = read('scenarios').set_index('case')
    g = read('by_group').set_index(['group', 'case']).sort_index()
    subsets = {'original': set(), 'above_090': suspect}
    for name, omit in subsets.items():
        kept = data.drop(list(omit))
        check(rules.at[name, 'n'], len(kept))
        recomputed = kept.groupby('group')[list(ref.index)].mean()
        check(recomputed.to_numpy(), g.xs(name, level='case')[ref.index].to_numpy())
        check(recomputed.mean(), rules.loc[name, ref.index])
    grouped = [(df[ref.index].to_numpy(), df.index.isin(suspect)) for _, df in data.groupby('group')]
    lo, hi = envelope(grouped)
    check(lo.min(axis=0), ref.minimum)
    check(hi.max(axis=0), ref.maximum)
    rows = [{'omitted': i, 'retained': len(data) - i, 'lists': comb(len(suspect), i), 'metric': k,
        'minimum': lo[i, j], 'maximum': hi[i, j]} for i in range(len(lo)) for j, k in enumerate(ref.index)]
    table = pd.DataFrame(rows)
    d = table.query("metric=='D28'").reset_index(drop=True)
    check(d.lists.sum(), 2 ** len(suspect))
    table.to_csv(out / 'by_omission_count.csv', float_format='%.10f', index=False)
    print(f'Checked {len(ref)} metric ranges by sorted prefixes and full enumeration.')
verify_by_size()
