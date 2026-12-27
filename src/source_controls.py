"""Retention, leverage of individual calibration candidates, switched roles and comparators."""
from layout import ROOT
from layout import OUT
import math
from functools import lru_cache
import numpy as np
import pandas as pd
import layout
from math import comb
import itertools
out = OUT / 'diagnostics'
out.mkdir(exist_ok=True)
G = 'ABCEFGHIJK'


@lru_cache(None)
def ratio(n, k):
    return np.array([math.comb(i, k) / math.comb(n, k) for i in range(n + 1)])


def alarm(y, pool, k=28, drop=0):
    # drop=1 iff every query is also a member of pool. Strictly lower count excludes self.
    a = np.searchsorted(np.sort(pool), y, side='left')
    return ratio(len(pool) - drop, k)[a]


def panel(x, p):
    # Return exact mean over panels of size 28 in pool p.
    return alarm(x, p).mean() * 100


def single_effect(x, c):
    # Change in recall conditional on a given candidate being included minus absent.
    n = len(c)
    a = np.searchsorted(np.sort(c), x, side='left')
    u = c[:, None] < x[None, :]
    aa = a[None, :] - u
    h = (u * ratio(n - 1, 27)[aa]).mean(1) * 100
    l = ratio(n - 1, 28)[aa].mean(1) * 100
    np.testing.assert_allclose(28 / n * h + (1 - 28 / n) * l, panel(x, c))
    return (h - l, l, h)
catalog = pd.read_csv(ROOT / 'ref/stitch_groups.csv', dtype=str)
ids = catalog.groupby('pixel_hash').id.min()
tests = set(catalog.query('split=="test"').pixel_hash)
main = []
pos = []
outlier = []
pseudoqueries = []
spat = []
deltas = []
J = set(catalog.query('fabric=="I" and label in ["01","02"] and split=="test"').pixel_hash)
defects = pd.read_csv(ROOT / 'ref/queries.csv')
jq = np.array([x in J for x in sorted(defects.query('group=="I" and defect==1').sha)])
assert jq.sum() == 38
holdout = pd.read_csv(ROOT / 'ref/holdout.csv')
safe = {}
for g in G:
    eligible = catalog[(catalog.fabric == g) & (catalog.mask_conflict == '0') & (catalog.positive == '0')]
    safe[g] = sorted(set(eligible.query('split!="test"').pixel_hash) - tests)


def membership(g, i):
    rng = np.random.default_rng(4000 + 100 * ord(g) + i)
    a = rng.permutation(safe[g])
    rng.permutation(28)
    bank = a[rng.permutation(128)].tolist()
    return (bank, sorted(set(safe[g]) - set(bank)))
for path in sorted((ROOT / 'jobs').glob('*.npz')):
    g, e, i = path.stem.split('_')
    z = np.load(path, allow_pickle=False)
    i = int(i)
    bank, outside = membership(g, i)
    rng = np.random.default_rng(np.random.SeedSequence([51041, ord(g), i]))
    bidx = rng.permutation(128)[:28].tolist()
    didx = rng.permutation(len(outside))[:28].tolist()
    f = dict(g=g, seed=i, bank=bank, outside=outside, small=[a for j, a in enumerate(bank) if j not in bidx],
        cal=[bank[j] for j in bidx], budget_idx=bidx, ref_idx=didx,
        normal=sorted(holdout.loc[holdout.group == g, 'sha']),
        defect=sorted(defects.loc[(defects.group == g) & (defects.defect == 1), 'sha']))
    assert f == layout.fold(g, i)
    if e == 'res':
        pseudoqueries.extend((dict(group=g, draw=i, pixel_hash=h, example=ids[h]) for h in outside))
    for mask in ('greedy10', 'matched10'):
        ix = z[mask + '_idx'].astype(int)
        v = ix % 784
        r = v // 28
        c = v % 28
        dist = np.minimum.reduce([r, 27 - r, c, 27 - c])
        spatial = np.bincount(v, minlength=784)
        for j, n in enumerate(spatial):
            spat.append([g, e, i, mask, j // 28, j % 28, n])
        nq = np.bincount(ix // 784, minlength=128)
        if mask == 'matched10':
            np.testing.assert_array_equal(nq, np.bincount(z['greedy10_idx'] // 784, minlength=128))
            rng = np.random.default_rng(6000 + 100 * i + 10)
            expected = np.concatenate([j * 784 + rng.choice(784, int(k), replace=False) for j,
                k in enumerate(nq)])
            np.testing.assert_array_equal(ix, expected)
        I = z[mask + '_outside']
        R = z[mask + '_inside']
        E = z[mask + '_excluded']
        q = z[mask + '_normal']
        D = z[mask + '_defect']
        pos.append(dict(group=g, enc=e, seed=i, method=mask, outer1_pct=(dist == 0).mean() * 100,
            outer2_pct=(dist < 2).mean() * 100, near_edge_single_ring_pct=(dist == 1).mean() * 100,
            central_cols8_pct=((c >= 10) & (c <= 17)).mean() * 100,
            center8_pct=((r >= 10) & (r <= 17)).mean() * 100,
            first1003_outer1_pct=(dist[:1003] == 0).mean() * 100 if mask == 'greedy10' else np.nan,
            quota_min=nq.min(), quota_max=nq.max(), no_source_count=(nq == 0).sum(),
            R_div_E_median_pct=np.median(R / E) * 100,
            atleast10pc=(R.astype(float) <= 0.9 * E.astype(float)).mean() * 100,
            atleast25pc=(R.astype(float) <= 0.75 * E.astype(float)).mean() * 100, source_shift=(E > R).sum()))
        if mask == 'greedy10':
            for lab, pool in [('E28', E), ('I0', I)]:
                je, l, h = single_effect(D, pool)
                j = np.argmax(pool)
                direction = 1 if lab == 'E28' else -1
                if g == 'I':
                    jr, jl, jh = single_effect(D[jq], pool)
                    addj = direction * (jl - panel(D[jq], pool))
                else:
                    addj = [np.nan] * len(pool)
                for hh, dd, dj in zip(bank if lab == 'E28' else outside, direction * (l - panel(D, pool)),
                    addj):
                    deltas.append([g, e, i, lab, hh, dd, dj])
                mx = (bank if lab == 'E28' else outside)[j]
                outlier.append(dict(group=g, enc=e, seed=i, pool=lab, n=len(pool), max_example=ids[mx],
                    max_hash=mx, top_index=j, top_score=pool[j], score2=np.sort(pool)[-2],
                    highest_ties=(pool == pool[j]).sum(), present_recall=h[j], absent_recall=l[j],
                    difference_pp=je[j], mean_recall=panel(D, pool), weight=28 / len(pool),
                    omit_gain_pp=l[j] - panel(D, pool)))
        for name, queries in [('Holdout', q), ('Outside', I)]:
            fx = 100 * alarm(queries, I, 28, int(name == 'Outside')).mean()
            fr = panel(queries, R)
            fe = panel(queries, E)
            main.append(dict(group=g, enc=e, seed=i, method=mask, queries=name, n=len(queries), R_pct=fr,
                E_pct=fe, I0_pct=fx, D_pp=fr - fe, R_I0_pp=fr - fx, E_I0_pp=fe - fx,
                ties=len(I) - len(np.unique(I))))
deltas = pd.DataFrame(deltas, columns=['group', 'enc', 'seed', 'pool', 'sha', 'delta_pp', 'jac_delta_pp'])
assert len(deltas) == 17890 and deltas.sha.nunique() == 1789
settings = pd.read_csv(OUT / 's5/settings.csv')
jac = pd.read_csv(OUT / 's5/jacquard.csv')
choices = []
for mod in ['res', 'wide', 'combined']:
    cc = deltas if mod == 'combined' else deltas[deltas.enc == mod]
    jj = jac if mod == 'combined' else jac[jac.enc == mod]
    ss = settings if mod == 'combined' else settings[settings.enc == mod]
    temp = cc.groupby(['group', 'sha'])[['delta_pp', 'jac_delta_pp']].mean().reset_index()
    temp['id'] = temp.sha.map(ids)
    temp['method'] = mod
    temp['group_pre_pp'] = temp.group.map(ss.groupby('group')['recall_pp_E-I0'].mean())
    temp['group_post_pp'] = temp.group_pre_pp + temp.delta_pp
    temp['macro_pre_pp'] = ss['recall_pp_E-I0'].mean()
    temp['macro_post_pp'] = temp['macro_pre_pp'] + temp.delta_pp / 10
    temp['jac_pre_pp'] = np.where(temp.group == 'I', jj.E_minus_I0_pp.mean(), np.nan)
    temp['jac_post_pp'] = temp.jac_pre_pp + temp.jac_delta_pp
    choices.append(temp)
choices = pd.concat(choices, ignore_index=True)
choices.to_csv(out / 'one_identity_omission.csv', index=False, float_format='%.9f')
T = pd.DataFrame(spat, columns=['group', 'enc', 'seed', 'method', 'row', 'col', 'count'])
T = T.groupby(['method', 'row', 'col'], as_index=False)['count'].sum()
T['retention_pct'] = 100 * T['count'] / (128 * 100)
T.to_csv(out / 'spatial_density.csv', index=False, float_format='%.8f')
P = pd.DataFrame(pseudoqueries)
print('Outside unique identities across all 5 draws', P.pixel_hash.nunique(), 'across 2545 slots')
assert P.groupby('draw').size().eq(509).all()
P.to_csv(out / 'outside_query_ids.csv', index=False)
df = pd.DataFrame(main)
di = pd.DataFrame(pos)
do = pd.DataFrame(outlier)
assert len(df) == 400
dd = df.pivot(index=['group', 'enc', 'seed', 'queries'], columns='method', values='D_pp').reset_index()
dd['interaction_pp'] = dd.greedy10 - dd.matched10
for name, tab in [('calibration_controls', df), ('control_interaction', dd), ('patch_locations', di),
    ('normal_leverage', do)]:
    tab.to_csv(out / (name + '.csv'), index=False, float_format='%.9f')
jobs = ROOT / 'jobs'
methods = ['greedy10', 'matched10']
rows, switches = ([], [])
table = np.array([comb(i, 28) / comb(128, 28) for i in range(129)])
for g in layout.G:
    fold = [layout.fold(g, s) for s in range(5)]
    for e in layout.ENC:
        zs = []
        for i, fi in enumerate(fold):
            p = jobs / f'{g}_{e}_{i}.npz'
            with np.load(p, allow_pickle=False) as z:
                scores = {m + '_' + key: z[m + '_' + key] for m in methods for key in ('outside', 'inside',
                    'excluded', 'normal')}
            zs.append(scores)
            for m in methods:
                r, x, q, y = [scores[m + '_' + k] for k in ('inside', 'excluded', 'normal', 'outside')]
                assert (x >= r).all()
                direct = (q[:, None] > r[None, :]).sum(axis=1)
                masked = (q[:, None] > x[None, :]).sum(axis=1)
                rows.append(dict(group=g, encoder=e, draw=i, selection=m, R_below_out_pct=100 * (r[:,
                    None] < y).mean(), E_below_out_pct=100 * (x[:, None] < y).mean(),
                    R_FPR_128_pct=100 * (direct == 128).mean(), R_FPR_28_pct=100 * table[direct].mean(),
                    E_FPR_28_pct=100 * table[masked].mean(),
                    gap_pp=100 * (table[direct] - table[masked]).mean()))
        # t belongs to bank i only. Anchors are outside both banks.
        for i, fi in enumerate(fold):
            for j, fj in enumerate(fold):
                if i == j:
                    continue
                ts = sorted(set(fi['bank']) & set(fj['outside']))
                anchors = sorted(set(fi['outside']) & set(fj['outside']))
                assert ts and anchors
                for m in methods:
                    r, x, y = [zs[i][m + '_' + k] for k in ('inside', 'excluded', 'outside')]
                    yj = zs[j][m + '_outside']
                    a = y[[fi['outside'].index(n) for n in anchors]]
                    b = yj[[fj['outside'].index(n) for n in anchors]]
                    for t in ts:
                        k, u = (fi['bank'].index(t), fj['outside'].index(t))
                        switches.append(dict(group=g, encoder=e, bank_i=i, bank_j=j, selection=m, sha=t,
                            n_anchors=len(a), R_pct=100 * (r[k] < a).mean(), E_pct=100 * (x[k] < a).mean(),
                            O_pct=100 * (yj[u] < b).mean()))
settings = pd.DataFrame(rows)
detail = pd.DataFrame(switches)
assert len(settings) == 200 and detail.sha.nunique() == 1425
assert detail.n_anchors.min() == 3
metrics = ['R_pct', 'E_pct', 'O_pct']
identity = detail.groupby(['selection', 'group', 'sha'], as_index=False)[metrics].mean()
groups = identity.groupby(['selection', 'group'])[metrics].mean()
groups['n_identities'] = identity.groupby(['selection', 'group']).size()
macro = groups.groupby('selection')[metrics].mean()
macro['n_identities'] = groups.groupby('selection').n_identities.sum()
b = settings.groupby('selection')[list(settings.columns[4:])].mean()
b['floor_share_pct'] = 100 * b.R_FPR_128_pct / b.R_FPR_28_pct
macro = macro.join(b)
macro.to_csv(out / 'role_summary.csv', float_format='%.9f')
groups.to_csv(out / 'switched_groups.csv', float_format='%.9f')
settings.to_csv(out / 'role_settings.csv', index=False, float_format='%.9f')
output = out
grouped = {}


def score(z, p, q):
    n = len(z[p])
    counts = np.searchsorted(np.sort(z[p]), z[q], side='left')
    return 100 * np.array([comb(j, 28) / comb(n, 28) for j in counts])
for path in sorted((ROOT / 'jobs').glob('*.npz')):
    g, e, s = path.stem.split('_')
    with np.load(path, allow_pickle=False) as f:
        # Columns: primary; disjoint comparator; direct minus excluded for within method
        v = []
        for method in ['greedy10', 'matched10']:
            r, x, i = [score(f, method + '_' + p, method + '_normal') for p in ['inside', 'excluded',
                'outside']]
            v.append([r - x, r - i, x - i])
        y = np.array(v)[0] - np.array(v)[1]
        grouped.setdefault(g, []).append(y.T)
groups = list(sorted(grouped))
v = [np.mean(grouped[g], axis=0) for g in groups]
assert sum(map(len, v)) == 163
rng = np.random.default_rng(52107)
M = 10000
sampled = np.zeros((M, 3))
for a in v:
    n = len(a)
    counts = rng.multinomial(n, np.ones(n) / n, size=M)
    sampled += counts @ a / (n * len(groups))
means = np.stack([a.mean(axis=0) for a in v])
group_sampled = means[rng.integers(len(groups), size=(M, len(groups)))].mean(axis=1)
r = pd.DataFrame(np.vstack([means.mean(axis=0), np.quantile(sampled, [0.025, 0.975], axis=0),
    np.quantile(group_sampled, [0.025, 0.975], axis=0), means]), index=['mean', 'image_2.5', 'image_97.5',
    'group_2.5', 'group_97.5'] + groups, columns=['interaction_R-E_pp', 'interaction_R-I0_pp',
    'interaction_E-I0_pp'])
old = pd.read_csv(OUT / 's5/uncertainty.csv').query('metric=="fpr" and contrast=="interaction"').iloc[0]
np.testing.assert_allclose(r.iloc[:5, 0], [old.macro_pp, old.image_low_pp, old.image_high_pp, old.group_low_pp,
    old.group_high_pp], atol=1e-07)
r.to_csv(output / 'alternate_interaction.csv')
# Independent candidate exclusion for the small outside pool.
r = pd.read_csv(ROOT / 'ref/stitch_groups.csv', dtype=str)
target = 'I_00_150'
t = r.loc[r.id == target, 'pixel_hash'].iloc[0]
safe = sorted(set(r.query('fabric=="I" and positive=="0" and split!="test" and mask_conflict=="0"').pixel_hash) - set(r.query('split=="test"').pixel_hash))
q = pd.read_csv(ROOT / 'ref/queries.csv')
j = set(r.query('fabric=="I" and split=="test" and label in ["01","02"]').pixel_hash)
d = sorted(q.query('group=="I" and defect==1').sha)
h = sorted(pd.read_csv(ROOT / 'ref/holdout.csv').query('group=="I"').sha)
assert len(d) == 132 and len(h) == 15
assert sum((i in j for i in d)) == 38
jac = np.array([i in j for i in d])


def rates(pool, query):
    n = len(pool)
    s = np.sort(pool)
    w = np.array([math.comb(i, 27) / math.comb(n, 28) for i in range(27, n)])
    rates = (query[:, None] > s[27:][None, :]).mean(0)
    y = 100 * rates @ w
    if n <= 29:
        b = np.mean([(query > max(o)).mean() for o in itertools.combinations(pool, 28)]) * 100
        np.testing.assert_allclose(y, b, rtol=0, atol=1e-10)
    return y
rows = []
for s in range(5):
    rng = np.random.default_rng(4000 + 100 * ord('I') + s)
    a = rng.permutation(safe).tolist()
    rng.permutation(28)
    b = [a[i] for i in rng.permutation(128)]
    x = sorted(set(safe) - set(b))
    assert len(x) == 29
    # Reconstruct full assignment, check against the common split routine before using the scores.
    rng = np.random.default_rng(np.random.SeedSequence([51041, ord('I'), s]))
    budget = rng.permutation(128)[:28].tolist()
    ref = rng.permutation(len(x))[:28].tolist()
    f = dict(g='I', seed=s, bank=b, outside=x, small=[a for i, a in enumerate(b) if i not in budget],
        cal=[b[i] for i in budget], budget_idx=budget, ref_idx=ref, normal=h, defect=d)
    for e in ['res', 'wide']:
        p = ROOT / 'jobs' / f'I_{e}_{s}.npz'
        assert f == layout.fold('I', s)
        z = np.load(p, allow_pickle=False)
        E = z['greedy10_excluded']
        I = z['greedy10_outside']
        which = 'I0' if t in x else 'E28'
        pool = I if t in x else E
        idx = x.index(t) if t in x else b.index(t)
        for outcome, y in [('all_defects', z['greedy10_defect']), ('stitches38', z['greedy10_defect'][jac]),
            ('normal', z['greedy10_normal'])]:
            ep = rates(E, y)
            ip = rates(I, y)
            en = rates(np.delete(E, idx), y) if t in b else ep
            inn = rates(np.delete(I, idx), y) if t in x else ip
            rows.append([e, s, outcome, which, len(pool), int((pool > pool[idx]).sum() + 1), ep, ip, ep - ip,
                en, inn, en - inn])
df = pd.DataFrame(rows,
    columns='encoder draw outcome pool n descending_rank E_before I_before difference_before E_after I_after difference_after'.split())
df.to_csv(out / 'I_00_150.csv', index=False, float_format='%.9f')
z = df.groupby(['encoder', 'outcome'])[['difference_before', 'difference_after']].mean()
x = pd.read_csv(out / 'one_identity_omission.csv')
for e in ['res', 'wide']:
    row = x.query('id==@target and method==@e').iloc[0]
    np.testing.assert_allclose(z.loc[e, 'stitches38'], [row.jac_pre_pp, row.jac_post_pp], atol=1e-08)
    np.testing.assert_allclose(z.loc[e, 'all_defects'], [row.group_pre_pp, row.group_post_pp], atol=1e-08)
settings = pd.read_csv(OUT / 's5/settings.csv')
levels = [('all', 'all')] + [('group', g) for g in layout.G] + [('seed', i) for i in range(5)]
rows = []
for axis, omit in levels:
    block = settings if axis == 'all' else settings[settings[axis] != omit]
    rows.append([axis, omit, len(block), block.fpr_pp_interaction.mean(), block['recall_pp_E-I0'].mean(),
        *[block.loc[block.enc == e, 'recall_pp_E-I0'].mean() for e in layout.ENC]])
pd.DataFrame(rows,
    columns='excluded_axis excluded_level nsettings interaction E28-I0_recall Res18_E28-I0_recall Wide_E28-I0_recall'.split()).to_csv(out / 'stability.csv',
    index=False)
