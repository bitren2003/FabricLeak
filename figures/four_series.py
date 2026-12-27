"""Assemble the four plotted series and calculate the paired FPR contrast."""
import numpy as np
import pandas as pd

COUNTS = (0, 1, 7, 14, 21, 24, 27, 28)
SERIES = (('greedy10', 'R'), ('greedy10', 'E'), ('matched10', 'R'), ('matched10', 'E'))
COLUMNS = ['G_R', 'G_E', 'M_R', 'M_E']
OUTSIDE = ['outside_' + key + '_pct' for key in COLUMNS]


def figure2_values(table):
    """Return one row per composition. Levels are in %, differences in pp."""
    rows = table.set_index(['method', 'protocol', 'k'], verify_integrity=True)
    index = [(m, rule, k) for k in COUNTS for m, rule in SERIES]
    if set(rows.index) != set(index):
        raise ValueError('Expected both rules for both selectors at all eight reuse counts.')
    ordered = rows.reindex(pd.MultiIndex.from_tuples(index, names=rows.index.names))
    rates = ordered.fpr_pct.to_numpy(dtype=float).reshape(len(COUNTS), 4)
    outside = 100 * ordered.outside_max_prob.to_numpy(dtype=float).reshape(len(COUNTS), 4)
    for data in (rates, outside):
        if not np.all((data >= 0) & (data <= 100)):
            raise ValueError('Nonfinite or out-of-range percentage.')
    if np.any(rates[:, ::2] < rates[:, 1::2] - 1e-8):
        raise ValueError('An excluded FPR exceeds its direct counterpart.')
    np.testing.assert_allclose(outside[0], 100, atol=1e-8, rtol=0)
    # At full reuse the archive uses a zero sentinel. Omit all four points.
    np.testing.assert_allclose(outside[-1], 0, atol=1e-8, rtol=0)
    values = pd.DataFrame(rates, columns=COLUMNS)
    values.insert(0, 'k', COUNTS)
    values['delta_pp'] = (rates[:, 0] - rates[:, 1]) - (rates[:, 2] - rates[:, 3])
    values[OUTSIDE] = outside
    return values
