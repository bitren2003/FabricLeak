"""Rebuild S2 and S3 rankings, reconstruct S4 scores and check historical subgroups."""
import numpy as np
import pandas as pd
from layout import ROOT
from layout import REF
from layout import OUT
from layout import G
from layout import ENC
from layout import csv_rows
DATA = ROOT / 'Data'
DEST = OUT / 'history'
WF = ('grid_cloth', 'yellow_cloth')
KEY = ['group', 'enc', 'seed', 'arm', 'method']


def load(name):
    return pd.read_csv(DATA / name, float_precision='round_trip')


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-10)


def inputs():
    wf = csv_rows(REF / 'wf_index.csv')
    ref = {}
    banks = {}
    for g in WF:
        rows = [r for r in wf if r['group'] == g and r['type'] != 'train' and (r['decision'] == 'keep')]
        ref[g] = [(r['sha'], int(r['type'] == 'defect')) for r in rows]
        train = {r['sha'] for r in wf if r['group'] == g and r['type'] == 'train'}
        test = set((x for x, y in ref[g]))
        assert test & train == {x for x, y in ref[g] if y == 0}
        assert len(train - test) == (2077 if g == 'grid_cloth' else 849)
        for r in csv_rows(REF / 'wf_banks.csv'):
            if r['fabric'] != g:
                continue
            bank = set(r['sha'].split())
            assert len(bank) == 128 and bank <= train
            banks[g, int(r['seed']), int(r['pct'])] = bank
    for r in csv_rows(REF / 'queries.csv'):
        ref.setdefault(r['group'], []).append((r['sha'], int(r['defect'])))
    for r in csv_rows(REF / 'banks.csv'):
        banks[r['group'], int(r['seed']), int(r['arm'])] = set(r['ids'].split())
    query = pd.DataFrame([(g, i, x, y) for g, u in ref.items() for i, (x, y) in enumerate(u)], columns=['group',
        'q', 'sha', 'defect'])
    assert not query.sha.duplicated().any()
    query.to_csv(DEST / 'query_lookup.csv', index=False)
    scores = []
    for stage, n in [(2, 26640), (3, 214380)]:
        a = load(f'S{stage}_scores.csv')
        b = a.merge(query, on=['group', 'q', 'defect'], validate='many_to_one')
        assert n == len(a) == len(b) and np.isfinite(b[['score', 'excluded']]).all().all()
        assert not b.duplicated(KEY + ['q']).any()
        scores.append(b)
    return (pd.concat(scores, ignore_index=True), ref, banks)


def matrix(y, v):
    d = v[y == 1, None] - v[y == 0]
    return (d > 0) + 0.5 * (d == 0)


def ranking(scores, ref, banks):
    crop = {r['sha']: int(r['retained']) > 0 for r in csv_rows(REF / 'crop.csv')}
    mats = {}
    ranked = []
    for (g, e, s, a, m), x in scores.groupby(KEY):
        x = x.sort_values('q')
        assert list(x.sha) == [h for h, y in ref[g]]
        covered = x.sha.isin(banks[g, s, a]).to_numpy()
        assert np.array_equal(x.in_bank, covered)
        y = x.defect.to_numpy()
        v = x.score.to_numpy()
        u = x.excluded.to_numpy()
        assert np.all(u >= v - 1e-05)
        close(u[~covered], v[~covered])
        z = matrix(y, v)
        ex = matrix(y, u)
        mats[g, e, s, a, m] = (z, ex)
        # AP sums precision weighted by recall increments at distinct score values.
        order = np.argsort(-v)
        end = np.r_[np.diff(v[order]) != 0, True]
        tp = np.cumsum(y[order])[end]
        n = np.arange(1, len(y) + 1)[end]
        ap = np.sum(tp / n * np.diff(np.r_[0, tp])) / sum(y)
        fpr95 = ((n - tp) / (len(y) - sum(y)))[tp / tp[-1] >= 0.95][0]
        row = dict(group=g, enc=e, seed=s, arm=a, method=m, auc=z.mean(), excluded=ex.mean(), ap=ap,
            fpr95=fpr95)
        if g in WF:
            retained = np.array([crop[h] for h in x.sha[y == 1]])
            row.update(direct=z.mean() - ex.mean(), changed=((u - v)[y == 0] > 1e-05).mean(),
                cropped=z[retained].mean())
        else:
            row.update(exposed=covered.sum(), changed=(u - v > 1e-05).sum(), represented=(x['count'] > 0).sum())
        ranked.append(row)
    calc = pd.DataFrame(ranked).set_index(KEY).sort_index()
    calc.to_csv(DEST / 'ranking_settings.csv')
    # Macro comparison in report units, preserving the different S3 baselines.
    rows = []
    for phase, groups, comparator in [('S2', WF, 0), ('S3', G, 2), ('S3-D', 'D', 0)]:
        u = calc.reset_index()
        u = u[u.group.isin(list(groups))]
        for m, w in u.groupby('method'):
            av = w.groupby('arm').auc.mean() * 100
            end = 100 if phase == 'S2' else 1
            rows.append(dict(phase=phase, method=m, reference_arm=comparator, reuse_arm=end,
                reference_auc_pct=av[comparator], half_pct=av.get(50), reuse_auc_pct=av[end],
                delta_pp=av[end] - av[comparator]))
    pd.DataFrame(rows).to_csv(DEST / 'ranking_summary.csv', index=False)
    return mats


def wf_bootstrap(mats):
    draws = []
    for i, g in enumerate(WF):

        def diff(m):
            return np.mean([mats[g, e, s, 100, m][0] - mats[g, e, s, 0, m][0] for e in ENC for s in range(3)],
                0)
        z = np.array([diff('greedy10'), diff('greedy10') - diff('random10')])
        rng = np.random.default_rng(153 + i)
        _, n, k = z.shape
        reps = []
        for _ in range(10):
            pn = rng.multinomial(n, [1 / n] * n, 500) / n
            pk = rng.multinomial(k, [1 / k] * k, 500) / k
            reps.append(np.einsum('ij,kjl,il->ik', pn, z, pk, optimize=True))
        draws.append(np.concatenate(reps))
    ci = np.quantile(np.mean(draws, 0), [0.025, 0.975], axis=0)
    intervals.append(['S2 greedy10', 100 * np.mean([mats[g, e, s, 100, 'greedy10'][0].mean() - mats[g, e, s, 0,
        'greedy10'][0].mean() for g in WF for e in ENC for s in range(3)]), *100 * ci[:, 0]])
    print('S2 paired bootstrap, 5000 draws. Greedy AUROC change interval (pp)', 100 * ci[:, 0])


def stitch_bootstrap(mats):

    def reps(z, g):
        n, k = z.shape
        rng = np.random.default_rng(552 + ord(g))
        pn = rng.multinomial(n, [1 / n] * n, 3000) / n
        pk = rng.multinomial(k, [1 / k] * k, 3000) / k
        return (pn @ z * pk).sum(1)
    effects = {}
    for g, e, m in sorted({(g, e, m) for g, e, s, a, m in mats if g not in WF}):
        per_seed = []
        for s in range(3):
            clean, reuse, alt = [mats[g, e, s, a, m][0] for a in range(3)]
            base = clean if g == 'D' else alt
            excluded = mats[g, e, s, 1, m][1]
            per_seed.append([reuse - base, reuse - excluded, excluded - base, alt - clean, reuse - clean])
        z = np.mean(per_seed, 0)
        effects[g, e, m] = z[0]

    def agg(g, m='greedy10'):
        return np.mean([effects[g, e, m] for e in ENC], 0)

    def macro(v):
        draws = np.mean([reps(z, g) for z, g in zip(v, G)], 0)
        return [np.mean([z.mean() for z in v]), *np.quantile(draws, [0.025, 0.975])]
    d = agg('D')
    intervals.append(['S3 velveteen', 100 * d.mean(), *np.quantile(100 * reps(d, 'D'), [0.025, 0.975])])
    primary = macro([agg(g) for g in G])
    for m in ['greedy10', 'random10', 'matched10']:
        values = [agg(g) if m == 'greedy10' else agg(g) - agg(g, m) for g in G]
        intervals.append(['S3 greedy10' + ('' if m == 'greedy10' else ' minus ' + m),
            *np.multiply(macro(values), 100)])
    print('S3 paired interval, 3000 draws', 100 * np.array(primary))
    pd.DataFrame(intervals, columns=['contrast', 'estimate_pp', 'lower_pp',
        'upper_pp']).to_csv(DEST / 'ranking_intervals.csv', index=False)
intervals = []


def operating_points(scores):
    """Apply the archived split policies to each separate score vector."""
    hold = load('S4_holdout.csv')
    hs = {k: v.set_index('sha') for k, v in hold.groupby(KEY)}
    h = pd.read_csv(REF / 'holdout.csv')
    earlier = scores[scores.group.isin([*WF, 'D'])]
    role = {k: set(v.loc[v.in_bank == 1, 'sha']) for k, v in earlier.groupby(KEY)}
    decisions = {}
    rows = []
    for (g, e, s, arm, m), table in scores.groupby(KEY):
        x = table.set_index('sha').sort_index()
        defect = x[x.defect == 1].score.values
        if g in G:
            if (g, e, s, arm, m) not in hs:
                continue
            n = hs[g, e, s, arm, m].loc[h[h.group == g].sha].score.values
            c = x[x.defect == 0]
            protocols = (['independent'], ['reused', 'excluded'], ['rebuilt'])[arm]
        else:
            if m not in ('greedy1', 'greedy10', 'random10', 'matched10'):
                continue
            reuse = 1 if g == 'D' else 50
            if arm not in (0, reuse):
                continue
            mask = x.index.isin(role[g, e, s, reuse, m])
            c = x[mask]
            n = x[(x.defect == 0) & ~mask].score.values
            protocols = ['independent'] if arm == 0 else ['reused', 'excluded']
        for protocol in protocols:
            cv = c.excluded.values if protocol == 'excluded' else c.score.values
            md = np.median(cv)
            for rule, t in [('max', max(cv)), ('q95', np.sort(cv)[int(np.ceil(0.95 * len(cv))) - 1]), ('mad',
                md + 3 * 1.4826 * np.median(abs(cv - md)))]:
                fp = (n > t).astype(float)
                tp = (defect > t).astype(float)
                decisions[g, e, s, m, protocol, rule] = (fp, tp)
                rows.append([g, e, s, m, protocol, rule, t, len(c), len(n), len(defect), fp.sum(), tp.sum(),
                    fp.mean(), tp.mean(), (1 + tp.mean() - fp.mean()) / 2])
    d = pd.DataFrame(rows,
        columns='group enc seed method protocol rule threshold ncal nnormal ndefect FP TP fpr recall ba'.split())
    assert len(d) == 3420
    d.to_csv(DEST / 'metrics.csv', index=False)
    body = d[d.group.isin(list(G))]
    body.groupby(['method', 'rule', 'protocol'])[['fpr', 'recall', 'ba']].mean().to_csv(DEST / 'S4_macro.csv')
    d[~d.group.isin(list(G))].groupby(['group', 'method', 'rule', 'protocol'])[['fpr', 'recall',
        'ba']].mean().to_csv(DEST / 'earlier_controls.csv')

    # Retrospective operating-point contrasts with the same S4 test panels.
    settings = body[body.rule == 'max'].set_index(['group', 'enc', 'seed', 'method', 'protocol'])
    t = settings.threshold.unstack()
    fr = settings.fpr.unstack()
    checks = pd.DataFrame({'ratio': t.reused / t.excluded, 'R_E_pp': 100 * (fr.reused - fr.excluded),
                           'R_I_pp': 100 * (fr.reused - fr.independent)})
    z = checks.groupby('method').agg({'ratio': 'median', 'R_E_pp': 'mean', 'R_I_pp': 'mean'})
    z.rename(columns={'ratio': 'median_R_over_E'}).to_csv(DEST / 'S4_ratios.csv')

    def contrast(a, b, j):
        return [np.mean([decisions[g, e, s, 'greedy10', a, 'max'][j] - decisions[g, e, s, 'greedy10', b,
            'max'][j] for e in ENC for s in range(3)], axis=0) for g in G]
    ci = []
    for label, a, b, j in [('FPR R-I', 'reused', 'independent', 0), ('FPR R-E', 'reused', 'excluded', 0),
        ('Recall E-I', 'excluded', 'independent', 1)]:
        v = contrast(a, b, j)
        rng = np.random.default_rng(42107)
        u = np.array([i.mean() for i in v])
        bs = np.mean([rng.choice(i, (10000, len(i))).mean(1) for i in v], axis=0)
        gb = rng.choice(u, (10000, len(u))).mean(1)
        ci.append([label, 100 * u.mean(), *np.quantile(100 * bs, [0.025, 0.975]), *np.quantile(100 * gb, [0.025,
            0.975])])
    pd.DataFrame(ci,
        columns='contrast estimate_pp image_lo image_hi group_lo group_hi'.split()).to_csv(DEST / 'S4_intervals.csv',
        index=False)
    close(ci[0][1], 66.13654419448031)
    assert round(ci[1][1], 2) == 67.3
    print('S4 primary change and intervals', ci[0])
if __name__ == '__main__':
    DEST.mkdir(parents=True, exist_ok=True)
    scores, ref, banks = inputs()
    mats = ranking(scores, ref, banks)
    wf_bootstrap(mats)
    stitch_bootstrap(mats)
    operating_points(scores)
