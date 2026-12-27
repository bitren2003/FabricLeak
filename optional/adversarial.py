"""Optional sensitivity analyses for single-query replacement and single-source eligibility."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from math import comb, factorial
from itertools import combinations
import argparse
import hashlib
from functools import lru_cache
import numpy as np
import pandas as pd


def inputs():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = {f: digest for digest, f in (ln.split('  ',
        1) for ln in (root / 'SHA256SUMS').read_text().splitlines())}
    file = root / 'data/scores.zip'
    if hashlib.sha256(file.read_bytes()).hexdigest() != manifest['data/scores.zip']:
        raise SystemExit('The score archive differs from the manifest.')
    if args.out.exists():
        raise SystemExit('Choose a new output directory.')
    if not __debug__:
        raise SystemExit('Leave assertions enabled.')
    args.out.mkdir(parents=True)
    return (args.out, ZipFile(file))
out, z = inputs()
read = lambda f: pd.read_csv(z.open('ref/' + f + '.csv'), dtype=str)
m = read('stitch_groups')
meta = m[m.id == m.example_id].set_index('pixel_hash')
q = read('queries')
banks = read('banks')
h = read('holdout')


@lru_cache(None)
def maxlaw(n):
    return np.array([comb(j, 27) / comb(n, 28) for j in range(n)])


def expected(x, d):
    t = np.sort(x)
    return 100 * (d[:, None] > t).mean(0) @ maxlaw(len(x))


def drop_one(x, d):
    """Dot each leave-one-out order statistic sequence against the common rank masses."""
    j = np.argsort(x)
    t = x[j]
    r = 100 * (d[:, None] > t).mean(0)
    weights = maxlaw(len(x) - 1)
    pre = np.r_[0.0, np.cumsum(weights * r[:-1])]
    post = np.r_[np.cumsum((weights * r[1:])[::-1])[::-1], 0.0]
    return (pre + post)[np.argsort(j)]


def gap_max(a, b):
    scores = np.unique(np.r_[a, b, np.inf])
    k = maxlaw(len(a))
    hit = lambda t: (scores[:, None] > np.sort(t)) @ k
    return 100 * (hit(a) - hit(b)).max()
events = []
rows = []
single = []
leverage = []
source_effect = []
local = []
for g in 'ABCEFGHIJK':
    pool = sorted(set(m[(m.fabric == g) & (m.split != 'test') & (m.positive == '0') & (m.mask_conflict == '0')].pixel_hash) - set(m[m.split == 'test'].pixel_hash))
    nh = sorted(h[h.group == g].sha)
    defect = sorted(q[(q.group == g) & (q.defect == '1')].sha)
    crit = np.array([meta.loc[i, 'label'] in ('01', '02') for i in defect])
    for s in range(5):
        rng = np.random.default_rng(4000 + 100 * ord(g) + s)
        selected = rng.permutation(pool)[:128]
        rng.permutation(28)
        bank = selected[rng.permutation(128)].tolist()
        if s < 3:
            ref = banks[(banks.group == g) & (banks.arm == '0') & (banks.seed == str(s))].ids.item().split()
            assert bank == ref
        outside = sorted(set(pool) - set(bank))
        for e in ('res', 'wide'):
            with np.load(BytesIO(z.read(f'jobs/{g}_{e}_{s}.npz')), allow_pickle=False) as a:
                E, I, N, D = [a['greedy10_' + role] for role in ('excluded', 'outside', 'normal', 'defect')]
                T = D[crit]
                d0 = expected(E, D) - expected(I, D)
                omit = np.r_[drop_one(E, D) - expected(I, D), expected(E, D) - drop_one(I, D)]
                for ident, val in zip(bank + outside, omit):
                    leverage.append([g, s, e, meta.loc[ident, 'id'], d0, val])
                if g == 'I':
                    ident = meta[meta.id == 'I_00_150'].index.item()
                    # Check every potential calibration omission on the 38-image subgroup.
                    critical = np.r_[drop_one(E, T) - expected(I, T), expected(E, T) - drop_one(I, T)]
                    for who, delta in zip(bank + outside, critical, strict=True):
                        local.append([e, s, meta.loc[who, 'id'], expected(E, T) - expected(I, T), delta])
                    assert len(outside) == 29
                    before = expected(E, T) - expected(I, T)
                    if ident in outside:
                        # Reducing the panel pool by one leaves the only possible panel.
                        after = expected(E, T) - np.mean(T > max(np.delete(I, outside.index(ident)))) * 100
                    else:
                        after = expected(np.delete(E, bank.index(ident)), T) - expected(I, T)
                    rows.append([g, s, e, before, after])
                dif = []
                hi = []
                eligibility = []
                for method in ('greedy10', 'matched10'):
                    a1, b1, c1 = [a[method + '_' + name] for name in ('inside', 'excluded', 'normal')]
                    law = maxlaw(128)
                    gap = 100 * (np.greater(c1[:, None], np.sort(a1)).astype(float) - np.greater(c1[:, None],
                        np.sort(b1))) @ law
                    dif.append(gap)
                    hi.append(gap_max(a1, b1))
                    # A source outside the bank cannot affect R28 or E28 in this setting.
                    eligibility.append(np.r_[drop_one(a1, c1) - drop_one(b1, c1), np.full(len(outside),
                        gap.mean())])
                val = dif[0] - dif[1]
                for who, newgap in zip(bank + outside, eligibility[0] - eligibility[1], strict=True):
                    source_effect.append([g, e, s, meta.loc[who, 'id'], val.mean(), newgap])
                for ident, x in zip(nh, val):
                    single.append([g, e, s, ident, len(nh), x, -hi[1], hi[0]])

                def pmf(t):
                    th = np.sort(t)
                    return (maxlaw(len(t)), (D[:, None] > th).sum(0), (N[:, None] > th).sum(0))

                def event(t, v):
                    pa, fa, na = pmf(t)
                    pb, fb, nb = pmf(v)
                    moment = np.outer(pa, pb)
                    same = na[:, None] == nb
                    change = fa[:, None] - fb
                    loss = 100 * change < -2 * len(D)
                    gain = 100 * change > 2 * len(D)
                    return np.array([100 * moment[same & u].sum() for u in [loss, gain, change != 0, same]])
                loss, gain, anychange, same = event(E, I)
                ee = event(E, E)[0]
                events.append([g, e, s, val.mean(), d0, loss, gain, loss - gain, loss - ee, anychange,
                    anychange - loss - gain, same])
ev = pd.DataFrame(events,
    columns='group encoder draw primary recall loss gain directional EI_minus_EE any_change small_change same'.split())
ev.to_csv(out / 'event_crosscheck.csv', index=False)
agg = ev.groupby('group').mean(numeric_only=True).drop(columns='draw')
assert len(ev) == 100 and len(agg) == 10
print('Equal group means', agg.mean().to_dict())
# Exact empirical bootstrap of 10 group means. Stars and bars gives 92,378 weight vectors.
freq = np.array([np.diff((-1, *cuts, 19)) - 1 for cuts in combinations(range(19), 9)])
prob = factorial(10) / np.prod(np.array([factorial(n) for n in range(11)])[freq], axis=1) / 10 ** 10
assert abs(prob.sum() - 1) < 1e-12
results = []
for key, v in agg.items():
    val = np.round(freq @ v.to_numpy() / 10, 12)
    order = np.argsort(val)
    ends = val[order][np.searchsorted(np.cumsum(prob[order]), [0.025, 0.975])]
    results.append([key, v.mean(), *ends])
exact = pd.DataFrame(results, columns=['metric', 'point', 'exact_lo', 'exact_hi'])
exact.to_csv(out / 'exact_groups.csv', index=False)
print(exact.to_string(index=False))
# Replace one normal with scores free to vary across settings and selectors.
t = pd.DataFrame(single, columns='group encoder draw sha n observed lower upper'.split())
b = t.groupby(['group', 'sha', 'n']).mean(numeric_only=True).drop(columns='draw').reset_index()
for key in ('lower', 'upper'):
    b[key] = agg.primary.mean() + (b[key] - b.observed) / (10 * b.n)
b.to_csv(out / 'one_normal_replacement.csv', index=False)
print('Replacement bounds', b.lower.min(), b.upper.max(), b[b.group == 'B'].to_string(index=False))
# Omit one source throughout all draws for calibration eligibility only.
d = pd.DataFrame(leverage, columns='group draw encoder id before after'.split())
new = d.groupby(['group', 'encoder', 'id'])[['before', 'after']].mean().reset_index()
gmean = ev.groupby('encoder').recall.mean()
new['overall_before'] = new.encoder.map(gmean)
new['overall_after'] = new.overall_before + (new.after - new.before) / 10
new.to_csv(out / 'one_eligibility_change.csv', index=False)
print(new.groupby('encoder').overall_after.agg(['min', 'max']))
print(new[new.overall_after < -2].to_string(index=False))
assert len(new) == 2 * 1789
jac = pd.DataFrame(rows, columns='group draw encoder before after'.split())
jac.to_csv(out / 'I_00_150_stitches38.csv', index=False)
print(jac.to_string(index=False))
# Check the primary contrast and the defect-specific screen separately.
t = pd.DataFrame(source_effect, columns='group encoder draw id before after'.split())
s = t.groupby(['group', 'id'])[['before', 'after']].mean().reset_index()
s['macro_before'] = agg.primary.mean()
s['macro_after'] = s.macro_before + (s.after - s.before) / 10
assert len(s) == 1789
s.to_csv(out / 'eligibility_primary.csv', index=False)
print('Primary contrast after a single eligibility omission, pp', s.macro_after.min(), s.macro_after.max())
f = pd.DataFrame(local, columns='encoder draw id before after'.split())
f['loss_before'] = f.before < -2
f['loss_after'] = f.after < -2
counts = f.groupby(['encoder', 'id'])[['loss_before', 'loss_after']].sum().reset_index()
counts.to_csv(out / 'jacquard_warnings.csv', index=False)
print('Jacquard sources triggering three or more flagged draws')
print(counts[counts.loss_after >= 3].to_string(index=False))
z.close()
