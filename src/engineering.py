"""Source of the maximum, group rates, eligibility and allocation diagnostics."""
from layout import ROOT
from layout import OUT
from pathlib import Path
import layout
from math import comb
from functools import lru_cache
import numpy as np
import pandas as pd
out = OUT / 'diagnostics'
out.mkdir(exist_ok=True)
out = OUT / 's5'


def load(k):
    return pd.read_csv(out / (k + '.csv'), dtype={'label': str})


def dump(df, k):
    df.to_csv(out / (k + '.csv'), index=False, float_format='%.10f')


@lru_cache(None)
def cum(n, k):
    return np.array([comb(i, k) / comb(n, k) for i in range(n + 1)])


def below(pool, q, k):
    return cum(len(pool), k)[np.searchsorted(np.sort(pool), q, side='left')]


def run(folder):
    rows = []
    for p in sorted(Path(folder).glob('*.npz')):
        g, e, s = p.stem.split('_')
        with np.load(p, allow_pickle=False) as d:
            for m in ['greedy10', 'matched10']:
                v = d[m + '_outside']
                q = d[m + '_normal']
                for k in [0, 1, 7, 14, 21, 24, 27]:
                    pr = below(v, q, 28 - k)
                    z = below(d[m + '_inside'], q, k)
                    h = below(d[m + '_excluded'], q, k)
                    a, b, c = [100 * p.mean() for p in [pr, pr * z, pr * h]]
                    assert a + 1e-09 >= b >= c - 1e-09
                    rows.append([g, e, int(s), m, k, 28 - k, a, b, c, a - b, a - c, 100 / (29 - k)])
    u = pd.DataFrame(rows,
        columns='group enc seed method k h outside_only_pct R_pct E_pct outside_minus_R_pp outside_minus_E_pp iid_reference_pct'.split())
    assert len(u) == 1400
    mean = u.groupby(['method', 'k', 'h'], as_index=False).mean(numeric_only=True).drop(columns='seed')
    plan = load('curve').query('rule=="max" and k<28')
    for protocol in ('R', 'E'):
        v = plan.query('protocol==@protocol').merge(mean, on=['method', 'k'], validate='one_to_one')
        np.testing.assert_allclose(v[protocol + '_pct'], v.fpr_pct, atol=1e-08)
    dump(mean, 'outside_only')
    dump(u, 'outside_only_by_setting')
    z = load('defects')
    z = z[~z.label.isin(['all', '01+02'])]
    v = z.groupby(['group', 'label', 'n_id'], as_index=False).mean(numeric_only=True).drop(columns='seed')
    assert len(v) == 70 and v.n_id.sum() == 1512
    dump(v, 'defect_cells')
    a = load('rates_by_group')
    b = a.query('k==0').merge(a.query('k==28'), on='group', suffixes=('_I', '_E'))
    b = b[['group', 'fpr_pct_I', 'fpr_pct_E', 'recall_pct_I', 'recall_pct_E', 'mc_recall_p05_pct_E',
        'mc_recall_p95_pct_E']].merge(load('fabric'), on='group')
    dump(b, 'group_rates')
    u = load('curve').query('method=="greedy10" and k==28 and protocol=="E"').set_index('rule')
    df = []
    for prev in [0.001, 0.01, 0.05]:
        for rule in ['q95', 'mad']:
            nf = 10000 * (1 - prev) * (u.at[rule, 'fpr_pct'] - u.at['max', 'fpr_pct']) / 100
            nt = 10000 * prev * (u.at[rule, 'recall_pct'] - u.at['max', 'recall_pct']) / 100
            df.append([prev, rule, nf, nt, nf / nt])
    dump(pd.DataFrame(df, columns=['fraction_defective', 'rule_vs_max', 'extra_false_flags_per_10000',
        'extra_detections_per_10000', 'cost_ratio_if_only_errors_cost']), 'workload')
run(ROOT / 'jobs')
out = OUT / 'diagnostics'


def dist(pool, normal, defect):
    values = np.sort(pool)[27:, None]
    weights = np.array([comb(j - 1, 27) / comb(len(pool), 28) for j in range(28, len(pool) + 1)])
    return (weights, (normal > values).sum(1), (defect > values).sum(1))
ledger = pd.read_csv(layout.REF / 'stitch_groups.csv')
labels = ledger.loc[ledger.id.eq(ledger.example_id)].set_index('pixel_hash')
assert labels.index.is_unique
c = ledger.loc[ledger.mask_conflict.eq(1)]
assert c.pixel_hash.nunique() == 47 and c.positive.eq(1).all()
assert c.groupby('pixel_hash')[['fabric', 'label', 'positive']].nunique().max().max() == 1
assert c.groupby('pixel_hash').mask_hash.nunique().min() > 1
omit = c.loc[c.fabric.isin(list(layout.G)) & c.split.eq('test')].drop_duplicates('pixel_hash')
omit[['fabric', 'label', 'id', 'example_id', 'spans_splits']].to_csv(out / 'conflicts.csv', index=False)
assert len(omit) == 12


def rate(y, a, k=28):
    return np.array([100 * comb(int(n), k) / comb(len(a), k) for n in np.searchsorted(np.sort(a), y,
        side='left')])


def bounds(d, step, num):
    return [(d.sum() + num * fn(step)) / (len(d) + num) for fn in (min, max)]
rows = []
bgt = []
grade = []
flags = []
candidate_table = pd.read_csv(ROOT / 'ref/candidates.csv')
short = candidate_table[candidate_table['corr'] > 0.90]
assert short['source'].nunique() == 23 and short['query'].nunique() == 17 and (len(short) == 25)
for g in layout.G:
    gi = layout.groups()[g]
    miss = omit[omit.fabric.eq(g)]
    extra = len(miss)
    extrak = miss.label.isin([1, 2]).sum()
    mark = short[short.group.eq(g)]
    tags = labels.loc[gi['D']].label.values
    crit = np.isin(tags, [1, 2])
    flagged = labels.loc[gi['H']].id.isin(mark['query']).values
    flags.append([g, len(gi['H']), sum(flagged), len(gi['safe']), mark['source'].nunique(),
        len(gi['safe']) - mark['source'].nunique()])
    for enc in layout.ENC:
        for s in range(5):
            fold = layout.fold(g, s)
            with np.load(ROOT / 'jobs' / f'{g}_{enc}_{s}.npz', allow_pickle=False) as z:
                for m in ['greedy10', 'matched10']:
                    inside = z[m + '_inside']
                    excluded = z[m + '_excluded']
                    outside = z[m + '_outside']
                    grade.append([g, enc, s, m, int((excluded > inside).sum()),
                        int((excluded > inside * 1.001).sum()), int((inside <= excluded * 0.9).sum()),
                        int((inside[:, None] == outside).sum()), int((excluded[:, None] == outside).sum())])
                sel = 'greedy10_'
                n = z[sel + 'normal']
                y = z[sel + 'defect']
                E = z[sel + 'excluded']
                I = z[sel + 'outside']
                inc = rate(y, I)
                exc = rate(y, E)
                d = exc - inc
                # All values of the step function y -> P_E(y)-P_I(y) for the strict rule.
                t = np.r_[E, I, np.inf]
                step = rate(t, E) - rate(t, I)
                low, high = bounds(d, step, extra)
                kl, kh = bounds(d[crit], step, extrak)
                # For 01+02 only, calculate probability of any NET loss in detected count
                # with the same observed false positives (strictly fixed test scores).
                a, fp, tp = dist(E, n, y[crit])
                b, fp0, tp0 = dist(I, n, y[crit])
                same = fp[:, None] == fp0
                loss = tp[:, None] < tp0
                prob = 100 * np.outer(a, b)[same & loss].sum()
                rows.append([g, enc, s, len(y), extra, d.mean(), low, high, crit.sum(), extrak,
                    inc[crit].mean(), exc[crit].mean(), d[crit].mean(), kl, kh, prob, rate(n,
                    I)[~flagged].mean(), rate(n, E)[~flagged].mean()])
                hit0 = z['small100_defect'][crit] > z['small100_cal'].max()
                for m in ['greedy10', 'equal7840']:
                    hit = z[m + '_defect'][crit] > z[m + '_excluded'][fold['budget_idx']].max()
                    dn = int(hit.sum()) - int(hit0.sum())
                    tot = int(crit.sum() + extrak)
                    bgt.append([g, enc, s, m, crit.sum(), hit0.sum(), hit.sum(), (hit & ~hit0).sum(),
                        (hit0 & ~hit).sum(), dn, 100 * dn / crit.sum(), 100 * (dn - extrak) / tot,
                        100 * (dn + extrak) / tot])


def save(rows, cols, stem):
    df = pd.DataFrame(rows, columns=cols.split())
    df.to_csv(out / (stem + '.csv'), index=False, float_format='%.10f')
    return df
gdf = save(grade, 'group enc draw method strict_up up_gt_0p1pctR below_E_by10pct ties_R_vs_O ties_E_vs_O',
    'rank_diagnostic')
save(flags, 'group n_normal n_flag pool n_source pool_after_hypothetical_removal', 'candidate_pressure')
v = save(rows,
    'group enc draw n_dense extra d lower upper n extra_key I0 E28 diff min_key max_key same_FP_net_loss_pct clean_I0 clean_E28',
    'fabric_settings')
u = save(bgt, 'group enc draw bank n reserve full gains losses net diff min_key max_key', 'allocation_settings')
for df, keys, name in [(v, ['group', 'enc'], 'critical'), (u, ['group', 'enc', 'bank'], 'budget')]:
    df['warn'] = df['diff'] < -2
    df['warn_min'] = df['max_key'] < -2
    df['warn_max'] = df['min_key'] < -2
    tab = df.groupby(keys).agg({**{j: 'mean' for j in df.columns if j not in keys + ['draw', 'warn', 'warn_min',
        'warn_max']}, **{j: 'sum' for j in ['warn', 'warn_min', 'warn_max']}})
    tab.to_csv(out / (name + '.csv'), float_format='%.9f')
    if name == 'critical':
        assert set(tab.loc[tab.warn >= 3].index.get_level_values('group')) == set('BCEFGH')
control = pd.read_csv(OUT / 's5/jacquard.csv').sort_values(['enc', 'seed'])
observed = v[v.group == 'I'].sort_values(['enc', 'draw'])
np.testing.assert_allclose(observed['diff'], control['E_minus_I0_pp'], atol=1e-07)
np.testing.assert_allclose(v.groupby('group').d.mean(),
    pd.read_csv(OUT / 's5/group_rates.csv')['recall_pp_E-I0'], atol=1e-07)
assert v.n.sum() == 4410
print('PASS. Eligibility, fixed-bank and fixed-allocation sensitivity checked.')
s = pd.read_csv(ROOT / 'ref/stitch_groups.csv', dtype=str)
a = s[s.id == s.example_id].set_index('pixel_hash')
q = pd.read_csv(ROOT / 'ref/queries.csv', dtype=str)
rows = []
for f in sorted((ROOT / 'jobs').glob('*.npz')):
    g, e, d = f.stem.split('_')
    d = int(d)
    hs = sorted(q[(q.group == g) & (q.defect == '1')].sha)
    chosen = np.random.default_rng(np.random.SeedSequence([51041, ord(g), d])).permutation(128)[:28]
    with np.load(f, allow_pickle=False) as z:
        b = z['small100_defect']
        u = z['small100_cal'].max()
        assert len(b) == len(hs)
        for bank in ('greedy10', 'equal7840'):
            v = z[bank + '_excluded'][chosen].max()
            m = z[bank + '_defect']
            for h, x, y in zip(hs, b, m):
                rows.append([a.at[h, 'id'], g, a.at[h, 'label'], h, e, d, bank, x, u, y, v, int(x > u),
                    int(y > v), ('same_miss', 'gain', 'loss', 'same_hit')[int(x > u) * 2 + int(y > v)]])
b = pd.DataFrame(rows,
    columns='id group label sha enc draw bank reserve_score reserve_threshold reuse_score reuse_threshold reserve_hit reuse_hit outcome'.split())
assert len(b) == 1512 * 2 * 5 * 2 and b.sha.nunique() == 1512
b.to_csv(out / 'budget_pairs.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
b.groupby(['group', 'label', 'enc', 'draw', 'bank',
    'outcome']).size().unstack(fill_value=0).to_csv(out / 'budget_by_label.csv')
j = b[(b.group == 'I') & b.label.isin(['01', '02']) & (b.enc == 'res')]
e = j[j.draw.isin([2, 3])].pivot(index='id', columns=['bank', 'draw'], values='outcome')
s = e['greedy10', 2].eq('loss') & e['greedy10', 3].eq('loss')
assert s.sum() == 4 and {'I_01_005', 'I_02_018'} <= set(e[s].index)
z = j.pivot(index='id', columns=['bank', 'draw'], values='outcome')
e.to_csv(out / 'jacquard_2_3.csv')
u = pd.read_csv(ROOT / 'ref/stitch_groups.csv', dtype=str)
ident = set(u.loc[(u.fabric == 'I') & u.label.isin(['01', '02']), 'pixel_hash'])
q = pd.read_csv(ROOT / 'ref/queries.csv', dtype=str)
i_idx = [h in ident for h in sorted(q.loc[(q.group == 'I') & (q.defect == '1'), 'sha'])]
assert sum(i_idx) == 38
rows = []
for f in sorted((ROOT / 'jobs').glob('*.npz')):
    g, e, s = f.stem.split('_')
    pos = np.random.default_rng(np.random.SeedSequence([51041, ord(g), int(s)])).permutation(128)[:28]
    with np.load(f, allow_pickle=False) as d:
        for m in ['small100', 'greedy10', 'equal7840']:
            cals = {'I28': d[m + '_cal']} if m == 'small100' else {f'{p}{n}': d[m + '_' + k][pos if n == 28 else np.arange(128)] for p,
                k in [('R', 'inside'), ('E', 'excluded')] for n in [28, 128]}
            for proto, cal in cals.items():
                n = len(cal)
                z = np.sort(cal.astype(float))
                mad = lambda x: np.median(x) + 3 * 1.4826 * np.median(np.abs(x - np.median(x)))
                cuts = {'max': z[-1], 'Q95': z[int(np.ceil(0.95 * n)) - 1], 'MAD_squared': mad(z),
                    'MAD_euclidean': mad(np.sqrt(z)) ** 2}
                if n == 128:
                    cuts.update({'r124': z[123], 'r125': z[124]})
                for rule, t in cuts.items():
                    fp = np.mean(d[m + '_normal'] > t) * 100
                    hits = d[m + '_defect'] > t
                    rec = hits.mean() * 100
                    rows.append([g, e, int(s), m, proto, rule, t, fp, rec,
                        int(hits[i_idx].sum()) if g == 'I' else np.nan])
a = pd.DataFrame(rows, columns=['g', 'enc', 'seed', 'bank', 'cal', 'rule', 'threshold_squared', 'fpr_pct',
    'recall_pct', 'jacq38_hits'])
assert len(a) == 4400
a.to_csv(out / 'all128_cells.csv', index=False)
b = a.groupby(['bank', 'cal', 'rule'])[['fpr_pct', 'recall_pct', 'jacq38_hits']].mean()
b.to_csv(out / 'all128_means.csv')
for r in pd.read_csv(OUT / 's5/fixed_budget.csv').itertuples():
    if r.acquisition_n == 128:
        np.testing.assert_allclose(b.loc[r.method, r.protocol + '28', 'max'].values[:2], [r.fpr_pct,
            r.recall_pct], atol=1e-08)
# Paired diagnostics for the retained 28-image list at alternative rules.
q = a.set_index(['bank', 'cal', 'rule', 'g', 'enc', 'seed'])[['fpr_pct', 'recall_pct',
    'jacq38_hits']].sort_index()
summ = []
for rule in ['max', 'Q95', 'MAD_squared', 'MAD_euclidean']:
    for bank in ['greedy10', 'equal7840']:
        base = q.loc['small100', 'I28', rule]
        alt = q.loc[bank, 'E28', rule]
        d = alt - base
        for enc in ['res', 'wide', 'pooled']:
            dx = d if enc == 'pooled' else d.xs(enc, level='enc')
            jac = dx.loc['I'].groupby('seed').jacq38_hits.mean()
            summ.append([rule, bank, enc, dx.fpr_pct.mean(), dx.recall_pct.mean(), 100 * jac.mean() / 38,
                *jac.values, (100 * jac / 38 < -2).sum()])
summary = pd.DataFrame(summ, columns=['rule', 'bank', 'enc', 'fpr_change_pp', 'recall_change_pp',
    'jacq38_change_pp'] + ['jacq38_net_hits_seed' + str(i) for i in range(5)] + ['jacq38_n_below_minus2pp'])
summary.to_csv(out / 'fixed28_changes.csv', index=False)
