"""Alternative rank enumeration and post hoc S5 diagnostics.

Check the maximum distribution against direct panel counting.
"""
from layout import ROOT
from layout import OUT
import io
import json
import hashlib
from itertools import combinations
from math import comb
import pandas as pd
import numpy as np
KS = [0, 1, 7, 14, 21, 24, 27, 28]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def order(v, k=28):
    n = len(v)
    if k == 0:
        return (np.array([-np.inf]), np.ones(1))
    return (np.sort(v)[k - 1:], np.array([comb(i, k - 1) / comb(n, k) for i in range(k - 1, n)]))


def rates(t, query):
    return (np.asarray(query)[None, :] > t[:, None]).mean(1) * 100


def curve(a, b, q, k):
    # Rank distribution of each maximum, then combine the two independent maxima.
    x, px = order(a, k)
    y, py = order(b, 28 - k)
    p = px[:, None] * py
    return [np.sum(p * (x[:, None] > y)), np.sum(p * (x[:, None] < y)), np.sum(p * (x[:,
        None] == y))] + [np.sum(p * np.minimum(rates(x, v)[:, None], rates(y, v)[None, :])) for v in q]


def spread(v, query, m, k=28):
    # Mean conditional variance after randomly restricting the n-pool to m.
    # C1,C2 independent k-sets within one uniform m-subset of n. Intersection r
    # is hypergeometric(m,k,k). For two queries ordered by lower-score counts a<=b,
    # joint hit probability = choose(a,k)/choose(n,k) * choose(b-k,k-r)/choose(n-k,k-r).
    n = len(v)
    assert n >= m >= k
    q = np.sort(query)
    a = np.searchsorted(np.sort(v), q, side='left')
    single = np.array([comb(int(i), k) / comb(n, k) for i in a])
    fac = np.zeros(n + 1)
    for r in range(max(0, 2 * k - m), k + 1):
        pr = comb(k, r) * comb(m - k, k - r) / comb(m, k)
        fac[k:] += pr * np.array([comb(i - k, k - r) / comb(n - k, k - r) for i in range(k, n + 1)])
    cohit = (single * (2 * np.cumsum(fac[a][::-1])[::-1] - fac[a])).sum() / len(q) ** 2
    t, p = order(v, k)
    ef2 = np.sum(p * (rates(t, q) / 100) ** 2)
    var = ef2 - cohit
    assert var >= -1e-10
    return 100 * np.sqrt(max(var, 0))


def test():
    v = np.array([0.0, 1.0, 1.0, 2.0, 3.0, 4.0])
    q = np.array([0.0, 1.0, 3.0, 4.0, 4.0, 8.0])
    for n in [2, 3, 4, 5, 6]:
        brute = np.mean([np.var([100 * np.mean(q > max(z)) for z in combinations(pool,
            2)]) for pool in combinations(v, n)])
        np.testing.assert_allclose(spread(v, q, n, 2), np.sqrt(brute), atol=1e-05)


def run():
    out = OUT / 's5'
    test()
    out.mkdir(exist_ok=True, parents=True)

    def write(x, name):
        x.to_csv(out / (name + '.csv'), index=False, float_format='%.10f', encoding='utf-8-sig')

    class Files:

        def read(self, name):
            if name.startswith('out/jobs/'):
                file = ROOT / name[4:]
            elif name.startswith('out/'):
                file = OUT / name[4:]
            else:
                file = ROOT / name
            return file.read_bytes()
    z = Files()

    def read(n):
        return json.loads(z.read(n))

    def csv(n):
        return pd.read_csv(io.BytesIO(z.read('out/s5/' + n + '.csv')), dtype={'label': str})
    folds = {(f['g'], f['seed']): f for f in read('out/folds.json')}
    assert len(folds) == 50
    curves = csv('curves')
    contrasts = csv('contrasts')
    budget = csv('budget')
    ids = csv('identities')
    idx = ['group', 'enc', 'seed', 'method', 'protocol', 'k']
    qoff = curves.query('scope=="setting" and rule=="max"').set_index(idx)
    boff = budget.query('scope=="setting" and rule=="max"').set_index(idx[:-1])
    rows = []
    mechanism = []
    stab = []
    for (g, s), f in sorted(folds.items()):
        v, w, n, d = [set(f[k]) for k in ['bank', 'outside', 'normal', 'defect']]
        assert len(v) == 128 and len(w) >= 28 and (len(v | w | n | d) == sum(map(len, [v, w, n, d])))
        assert set(f['small']) | set(f['cal']) == v and len(f['small']) == 100 and (len(f['cal']) == 28)
        for e in ('res', 'wide'):
            path = f'out/jobs/{g}_{e}_{s}'
            data = z.read(path + '.npz')
            a = dict(np.load(io.BytesIO(data), allow_pickle=False))
            assert all((np.isfinite(i).all() for i in a.values()))
            np.testing.assert_array_equal(a['greedy10_idx'][:7840], a['equal7840_idx'])
            np.testing.assert_array_equal(np.bincount(a['greedy10_idx'] // 784, minlength=128),
                np.bincount(a['matched10_idx'] // 784, minlength=128))
            for m in ['greedy10', 'matched10', 'equal7840', 'small100']:
                get = lambda label: a[m + '_' + label]
                q = [get('normal'), get('defect')]
                assert len(q[0]) == len(n) and len(q[1]) == len(d)
                if m != 'matched10':
                    bc = {'I': get('cal')} if m == 'small100' else {'I': get('outside')[f['ref_idx']],
                        'R': get('inside')[f['budget_idx']], 'E': get('excluded')[f['budget_idx']]}
                    for p, scores in bc.items():
                        result = boff.loc[g, e, s, m, p]
                        np.testing.assert_allclose([result.fpr_pct, result.recall_pct],
                            [100 * np.mean(x > max(scores)) for x in q], rtol=0, atol=1e-09)
                if m not in ('greedy10', 'matched10'):
                    continue
                r, h, o = (get('inside'), get('excluded'), get('outside'))
                assert np.all(h >= r) and len(r) == 128 and (len(o) == len(w))
                dif = q[1][:, None] - q[0][None, :]
                auc = 100 * ((dif > 0) + 0.5 * (dif == 0)).mean()
                mechanism.append([g, e, s, m, auc, int((h > r).sum()), int(max(r) < min(q[1])),
                    float(np.median(r / h))])
                for p, a1 in [('R', r), ('E', h)]:
                    for k in KS:
                        yy = curve(a1, o, q, k)
                        rows.append([g, e, s, m, p, k] + yy)
                if m == 'greedy10':
                    x, px = order(h)
                    y, py = order(o)
                    mass = px[:, None] * py
                    fp, rec = [rates(x, y0)[:, None] - rates(y, y0)[None, :] for y0 in q]
                    ss = [g, e, s, len(o), mass[rec < -2 - 1e-09].sum() * 100, mass[fp > 2 + 1e-09].sum() * 100]
                    for q0 in q:
                        ss.extend([spread(o, q0, len(o)), spread(h, q0, 128), spread(h, q0, len(o))])
                    stab.append(ss)
    mx = pd.DataFrame(rows, columns=idx + ['inside_max_prob', 'outside_max_prob', 'tie_prob', 'fpr_pct',
        'recall_pct'])
    compare = mx.set_index(idx).sort_index()[['fpr_pct', 'recall_pct']] - qoff.sort_index()[['fpr_pct',
        'recall_pct']]
    assert len(compare) == 3200 and compare.abs().max().max() < 1e-09
    mm = mx.groupby(['method', 'protocol', 'k'], as_index=False).mean(numeric_only=True).drop(columns='seed')
    write(mm, 'max_source')
    mech = pd.DataFrame(mechanism, columns=['group', 'enc', 'seed', 'method', 'auroc_pct',
        'exclusion_raised_n_of_128', 'all_defects_above_max_R', 'median_R_over_E_score'])
    write(mech, 'self_matching')
    st = pd.DataFrame(stab, columns=['group', 'enc', 'seed', 'outside_n', 'pr_loss_gt_2pp_pct',
        'pr_more_fp_gt_2pp_pct'] + [q + '_' + i + '_sd_pp' for q in ['fpr', 'recall'] for i in ['I0', 'E28',
        'E28_equal_pool_rms']])
    write(st, 'conditional_stability')
    main = contrasts.query('scope=="setting" and rule=="max" and k==28 and (contrast=="interaction" or (method=="greedy10" and contrast=="E-I0"))')
    dd = main.pivot(index=idx[:3], columns='contrast', values=['fpr_pp', 'recall_pp'])
    dd.columns = ['_'.join(c) for c in dd.columns]
    dd = dd.reset_index()
    dd['era'] = np.where(dd.seed < 3, 'original', 'additional')
    write(dd, 'settings')
    write(dd.groupby(['era', 'enc']).mean(numeric_only=True).drop(columns='seed').reset_index(), 'era')
    write(dd.groupby(['group']).mean(numeric_only=True).drop(columns='seed').reset_index(), 'fabric')
    leave = pd.DataFrame([dict(omit=g,
        **dd[dd.group != g].mean(numeric_only=True).drop('seed').to_dict()) for g in sorted(dd.group.unique())])
    write(leave, 'leave_one_group')
    write(contrasts.query('scope=="overall" and contrast=="interaction"'), 'interaction')
    write(curves.query('scope=="overall"'), 'curve')
    write(budget.query('scope=="overall" and rule=="max"'), 'fixed_budget')
    write(csv('paired'), 'uncertainty')
    defects = csv('defects')
    write(defects.query('group=="I" and label=="01+02"'), 'jacquard')
    cc = defects[defects.label.isin(['01', '02', '03', '04', '05', '07', '10'])]
    labels = []
    for label, u in cc.groupby('label'):
        labels.append([label, int(u.n_id.sum() / 10)] + [np.average(u[k],
            weights=u.n_id) for k in ['greedy10_I0_pct', 'greedy10_E_pct', 'E_minus_I0_pp']])
    write(pd.DataFrame(labels, columns=['label', 'n_images', 'I0_recall_pct', 'E28_recall_pct',
        'recall_change_pp']), 'labels')
    write(contrasts.query('scope!="setting" and k==28 and rule=="max" and method=="greedy10" and contrast=="E-I0"'),
        'E_minus_I0')
    write(curves.query('scope=="group" and k in (0,28) and rule=="max" and method=="greedy10" and protocol=="E"'),
        'rates_by_group')
    write(budget.query('scope=="group" and rule=="max"'), 'budget_by_group')
    fp = csv('panel_overlap')
    ov = fp.groupby(['group', 'k'])[['unique_panels', 'mean_shared_pct', 'outside_pool']].mean().reset_index()
    write(ov, 'overlap')
    # Verify the post hoc chiffon example by image hash from the original manifest.
    import csv as cs
    mhash = {row['id']: row['pixel_hash'] for row in cs.DictReader(io.StringIO(z.read('ref/stitch_groups.csv').decode('utf-8-sig')))}
    f = folds['G', 0]
    with np.load(io.BytesIO(z.read('out/jobs/G_res_0.npz')), allow_pickle=False) as raw:
        h = raw['greedy10_excluded']
        ix = f['bank'].index(mhash['G_00_070'])
        assert h[ix] == max(h) and np.count_nonzero(h == h[ix]) == 1
        th, weights = order(h)
        rr = rates(th, raw['greedy10_defect'])
        print('G_00_070, E28 exact conditional recall % including and excluding this normal image', rr[-1],
            weights[:-1] @ rr[:-1] / weights[:-1].sum())
    ss = csv('stability').query('method=="greedy10" and rule=="max" and (k==28 or (k==0 and protocol=="E"))')
    print('Checked', len(compare), 'maximum-rule and', len(boff), 'fixed-allocation cells.')
