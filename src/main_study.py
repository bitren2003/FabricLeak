"""CPU-only S5 reconstruction from archived model scores and selection indices."""
import numpy as np
import pandas as pd
import layout as L
import stats
import overlap
import screen
import ranks
REPORT = L.OUT / 's5'


def historical_scores():
    """Recover arm-0 values with the same float32 conversion used for S5."""
    d = L.ROOT / 'Data'
    s3 = pd.read_csv(d / 'S3_scores.csv', float_precision='round_trip')
    s4 = pd.read_csv(d / 'S4_holdout.csv', float_precision='round_trip')
    q = pd.read_csv(L.REF / 'queries.csv')
    q['q'] = q.groupby('group').cumcount()
    s3 = s3.merge(q[['group', 'q', 'sha']], on=['group', 'q'], validate='many_to_one')
    lookup = {}
    for role, df in [('normal', s4), ('defect', s3[s3.defect == 1])]:
        ss = df[(df.arm == 0) & df.method.isin(L.M[:2]) & (df.group != 'D')]
        for (g, e, s, m), x in ss.groupby(['group', 'enc', 'seed', 'method']):
            y = x.sort_values('sha')
            assert list(y.sha) == L.fold(g, s)[role]
            lookup[g, e, s, m, role] = y.score.to_numpy().astype('float32').astype(float)
    assert len(lookup) == 240
    return lookup


def jobs():
    legacy = historical_scores()
    folds = [L.fold(g, s) for g in L.G for s in range(5)]
    L.save(L.OUT / 'folds.json', folds)
    rows = []
    for s in range(5):
        for g in L.G:
            f = L.fold(g, s)
            for e in L.ENC:
                file = L.ROOT / 'jobs' / f'{g}_{e}_{s}.npz'
                r = dict(g=g, enc=e, seed=s, budget_idx=np.array(f['budget_idx']),
                    ref_idx=np.array(f['ref_idx']))
                with np.load(file, allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['equal7840_idx'], z['greedy10_idx'][:7840])
                    np.testing.assert_array_equal(np.bincount(z['greedy10_idx'] // 784, minlength=128),
                                                  np.bincount(z['matched10_idx'] // 784, minlength=128))
                    for m in L.M:
                        idx = z[m + '_idx']
                        L.index_check(idx, 100 if m == 'small100' else 128, 10035 if m in L.M[:2] else 7840)
                        fields = ['normal', 'defect'] + (['cal'] if m == 'small100' else ['inside', 'excluded',
                            'outside'])
                        r[m] = {k: z[m + '_' + k].astype(float) for k in fields}
                        for k, v in r[m].items():
                            assert v.shape == (len(f['bank' if k in ('inside', 'excluded') else k]),)
                            assert np.isfinite(v).all() and np.all(v >= 0)
                        if s < 3 and m in L.M[:2]:
                            for k in ('normal', 'defect'):
                                np.testing.assert_array_equal(r[m][k], legacy[g, e, s, m, k])
                rows.append(r)
    assert len(rows) == 100
    print('Verified 100 jobs, 50 folds and 120 pairs of previously scored query vectors.')
    return rows


def run():
    REPORT.mkdir(parents=True, exist_ok=True)
    records = jobs()
    stats.selftest()
    decision = stats.analyse(records, REPORT)
    overlap.run(REPORT, 5)
    defects = screen.extra_tables(records, REPORT)
    action, _ = screen.screen(REPORT, decision, defects)
    print('S5 summaries, 22 paired contrasts and conditional intervals computed.')
    print('Primary interaction (pp)', decision['interaction_pp'], '|', action['action'])
    assert action['action'] == 'FULL_RISK_AND_METHOD_CANDIDATE'
    ranks.run()
if __name__ == '__main__':
    run()
