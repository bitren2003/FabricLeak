"""Stratify each selector by its own full-source alarm floor, then cross the two masks."""
from layout import ROOT
from layout import OUT
import numpy as np
import pandas as pd
from math import comb
out = OUT / 'diagnostics'
out.mkdir(exist_ok=True)
B = ROOT
a = []
rows = []
for f in sorted((B / 'jobs').glob('*.npz')):
    g, m, s = f.stem.split('_')
    data = {'group': g, 'model': m, 'draw': int(s)}
    with np.load(f, allow_pickle=False) as z:
        pairs = {}
        for L, p in [('G', 'greedy10_'), ('M', 'matched10_')]:
            R, E, Y = (z[p + k] for k in ('inside', 'excluded', 'normal'))
            assert len(R) == len(E) == 128 and np.all(R <= E)

            def risk(V):
                # score strictly exceeds a panel maximum
                return np.array([100 * comb(int((V < y).sum()), 28) / comb(len(V), 28) for y in Y])
            r, e = (risk(R), risk(E))
            always = Y > max(R)
            pairs[L] = (always, r - e)
            x = (r - e) * always
            y = (r - e) * ~always
            assert np.allclose(r[always], 100) and min(r - e) >= -1e-10
            data.update({L + '_' + k: v for k, v in dict(R=r.mean(), E=e.mean(), floor=100 * always.mean(),
                D=(r - e).mean(), A=x.mean(), B=y.mean(), npairs=len(Y),
                ratio90=100 * np.mean(R <= 0.9 * E)).items()})
        for key in ['D', 'A', 'B']:
            data['delta_' + key] = data['G_' + key] - data['M_' + key]
        a.append(data)
        h, d = pairs['G']
        j, b = pairs['M']
        labels = {'G_only': h & ~j, 'Both': h & j, 'M_only': ~h & j, 'Neither': ~h & ~j}
        assert np.all(np.sum(list(labels.values()), axis=0) == 1)
        for name, mask in labels.items():
            rows.append(dict(group=g, model=m, draw=int(s), cell=name, mass=100 * mask.mean(),
                G=np.mean(mask * d), M=np.mean(mask * b), contribution=np.mean(mask * (d - b))))
a = pd.DataFrame(a)
assert len(a) == 100 and np.allclose(a.delta_D, a.delta_A + a.delta_B)
a.to_csv(out / 'floor_settings.csv', index=False)
c = a.groupby('group').mean(numeric_only=True).drop(columns='draw')
c.loc['All'] = c.mean()
c.to_csv(out / 'floor_groups.csv', index=True)
np.testing.assert_allclose(c.at['All', 'delta_D'], 67.09162, rtol=0, atol=1e-06)
L = pd.DataFrame(rows)
L.to_csv(out / 'partition_detail.csv', index=False)
x = L.groupby('cell')[['mass', 'G', 'M', 'contribution']].mean()
print(x.round(5).to_string(), round(x.loc['G_only', 'contribution'] / x.contribution.sum(), 6))
x.to_csv(out / 'partition.csv')
np.testing.assert_allclose(x.contribution.sum(), c.at['All', 'delta_D'], atol=1e-10, rtol=0)
g_only = L[L.cell == 'G_only'].groupby('group').contribution.mean()
loo = pd.DataFrame({'omitted_group': g_only.index, 'G_only_contribution_pp': (g_only.sum() - g_only) / 9})
loo.to_csv(out / 'partition_leave_one_group.csv', index=False)
print('Greedy-only contribution, omitting one group', loo.G_only_contribution_pp.min(),
    loo.G_only_contribution_pp.max())
