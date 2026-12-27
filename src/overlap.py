"""Identity overlap among repeated calibration lists and across bank draws."""
from itertools import combinations
from pathlib import Path
import numpy as np
from layout import G
from layout import fold
from layout import groups
from stats import KS
from stats import _panels
from stats import _table


def _summary(counts, expected, size):
    if counts:
        mean = float(np.mean(counts))
        q05, med, q95 = np.quantile(counts, (0.05, 0.5, 0.95))
    else:
        mean = q05 = med = q95 = ''
    return dict(pairs=len(counts), mean_shared=mean, median_shared=med, p05_shared=q05, p95_shared=q95,
        expected_shared=expected, mean_shared_pct=100 * mean / size if counts else '')


def run(path, nseeds):
    """Each pair counted once. Percentiles describe overlaps, not confidence limits."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    panels, banks = ([], [])
    for g in G:
        folds = [fold(g, s) for s in range(nseeds)]
        pool = len(groups()[g]['safe'])
        for s, f in enumerate(folds):
            ni, no = (len(f['bank']), len(f['outside']))
            inside, outside = _panels(g, s, no)
            for k in KS:
                # Disjoint pools: bit i is one RGB identity in this fold.
                idx = np.column_stack((inside[:, :k], ni + outside[:, :28 - k]))
                masks = [sum((1 << int(i) for i in row)) for row in idx]
                counts = [(a & b).bit_count() for a, b in combinations(masks, 2)]
                expected = k * k / ni + (28 - k) ** 2 / no
                panels.append(dict(group=g, seed=s, k=k, inside_pool=ni, outside_pool=no, panels=len(masks),
                    unique_panels=len(set(masks)), **_summary(counts, expected, 28)))
        for name, n in (('bank', 128), ('small', 100)):
            images = [set(f[name]) for f in folds]
            pairs = {f'{i}-{j}': len(images[i] & images[j]) for i, j in combinations(range(nseeds), 2)}
            banks.append(dict(group=g, bank_n=n, pool_n=pool, seeds=nseeds, **_summary(list(pairs.values()),
                n * n / pool, n), by_seed_pair=' '.join((f'{p}={v}' for p, v in pairs.items()))))
    _table(path / 'panel_overlap.csv', panels)
    _table(path / 'bank_overlap.csv', banks)
