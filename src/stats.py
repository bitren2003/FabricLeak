"""Paired, image-identity based analysis. No neural inference."""
from functools import lru_cache
from math import comb
from pathlib import Path
import csv
import gzip
import io
import itertools
import json
import numpy as np


def thresholds(cal):
    """Each last axis contains a full 28-image list, never the test set."""
    cal = np.asarray(cal, dtype=np.float64)
    if cal.shape[-1] != 28 or not np.isfinite(cal).all():
        raise ValueError('Expected 28 finite normal scores in each calibration panel')
    z = np.sort(cal, axis=-1)
    median = (z[..., 13] + z[..., 14]) / 2
    mad = np.median(np.abs(cal - median[..., None]), axis=-1)
    return {'max': z[..., 27], 'q95': z[..., 26], 'mad': median + 3 * 1.4826 * mad}


@lru_cache(None)
def _prob(n, k):
    """Probability of drawing k of n without replacement, all in a subset of size j."""
    if not 0 <= k <= n:
        raise ValueError(f'Cannot choose {k} of {n}')
    return np.array([comb(j, k) / comb(n, k) for j in range(n + 1)], dtype=float)


def expected_max_alarm(inside, outside, query, k):
    """Exact conditional expectation for max. Test identities must be disjoint from both pools."""

    def lower(pool, size):
        below = np.searchsorted(np.sort(pool), query, side='left')
        return _prob(len(pool), size)[below]
    return lower(inside, k) * lower(outside, 28 - k)
# Study design. Keep panel draws aligned between encoders, samplers and rules.
GROUPS = 'ABCEFGHIJK'
ENCODERS = ('res', 'wide')
RULES = ('max', 'q95', 'mad')
KS = (0, 1, 7, 14, 21, 24, 27, 28)
SAMPLERS = ('greedy10', 'matched10')
PANELS = 100
PANEL_SEED, BOOT_SEED, BOOT_REPS = (51031, 52107, 10000)
CURVE = list(itertools.product(SAMPLERS, RULES, KS, ('R', 'E')))
CINDEX = {key: i for i, key in enumerate(CURVE)}
BUDGET = [('small100', 'I')] + list(itertools.product(('greedy10', 'equal7840'), ('R', 'E', 'I')))
FIELDS = ('fpr', 'recall')


def _table(path, rows):
    """Atomic writes. No pandas dependency."""
    tmp = path.with_suffix('.part')
    with tmp.open('wb') as raw:
        stream = gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0) if path.suffix == '.gz' else raw
        with io.TextIOWrapper(stream, encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    tmp.replace(path)


def _idx(v, n):
    z = np.asarray(v)
    if z.shape != (28,) or z.dtype.kind not in 'iu' or len(set(z)) != 28 or (z.min() < 0) or (z.max() >= n):
        raise ValueError('Invalid 28-image index panel')
    return z


def _validate(records):
    records = sorted(records, key=lambda r: (r['g'], r['enc'], r['seed']))
    nseeds = len(records) // (len(GROUPS) * len(ENCODERS))
    keys = [(r['g'], r['enc'], r['seed']) for r in records]
    if nseeds not in (1, 3, 5) or keys != list(itertools.product(GROUPS, ENCODERS, range(nseeds))):
        raise ValueError('Expected all groups, encoders and contiguous seeds 0..0, 0..2 or 0..4')
    counts = {}
    same = {}
    for r in records:
        g, s = (r['g'], r['seed'])
        n, d, m = (len(r['greedy10'][v]) for v in ('normal', 'defect', 'outside'))
        if n < 1 or d < 1 or m < 28 or (counts.setdefault(g, (n, d, m)) != (n, d, m)):
            raise ValueError('Unpaired populations ' + g)
        panel = (tuple(_idx(r['budget_idx'], 128)), tuple(_idx(r['ref_idx'], m)))
        if same.setdefault((g, s), panel) != panel:
            raise ValueError('Budget panels must agree across encoders')
        for name in ('greedy10', 'matched10', 'equal7840', 'small100'):
            a = r[name]
            lengths = dict(normal=n, defect=d)
            lengths.update(dict(cal=28) if name == 'small100' else dict(inside=128, excluded=128, outside=m))
            for k, size in lengths.items():
                x = np.asarray(a[k])
                if x.shape != (size,) or not np.isfinite(x).all():
                    raise ValueError(f'Invalid {g}/{name}/{k} scores')
            if name != 'small100' and np.any(np.asarray(a['excluded']) < np.asarray(a['inside'])):
                raise ValueError('Source exclusion decreased a calibration score')
    return (records, nseeds)


def _panels(g, s, n):
    rand = np.random.default_rng(np.random.SeedSequence([PANEL_SEED, ord(g), s]))

    def draws(size):
        return np.stack([rand.permutation(size)[:28] for _ in range(PANELS)])
    return (draws(128), draws(n))


def _sets(r, inn, ext):
    """All panel thresholds on one bank. Last axis indexes calibration repeats."""
    mc = np.empty((len(CURVE), 3, PANELS), dtype=np.float64)
    exact = {}
    dom = []
    for method in SAMPLERS:
        a = r[method]
        n, f = (np.asarray(a['normal']), np.asarray(a['defect']))
        q = np.concatenate((n, f))
        outside = np.asarray(a['outside'])
        queries = [np.sort(n), np.sort(f)]
        for k, protocol in itertools.product(KS, ('R', 'E')):
            inside = np.asarray(a['inside' if protocol == 'R' else 'excluded'])
            u = inn[:, :k]
            v = ext[:, :28 - k]
            cal = np.concatenate([inside[u], outside[v]], axis=1)
            for rule, t in thresholds(cal).items():
                i = CINDEX[method, rule, k, protocol]
                mc[i, 2] = t
                for col, query in enumerate(queries):
                    # Strict exceedance, including exact ties at the threshold.
                    mc[i, col] = (len(query) - np.searchsorted(query, t, side='right')) * (100 / len(query))
            p = expected_max_alarm(inside, outside, q, k)
            exact[method, k, protocol] = (p[:len(n)], p[len(n):])
            # Identify the most frequent maximum. Tied panels are separately counted.
            mx = cal.max(axis=1, keepdims=True)
            unique = (cal == mx).sum(axis=1) == 1
            ids = np.concatenate([u, 128 + v], axis=1)[np.arange(PANELS), cal.argmax(axis=1)]
            cnt = np.bincount(ids[unique], minlength=128 + len(outside))
            best = int(cnt.argmax())
            dom.append(dict(group=r['g'], enc=r['enc'], seed=r['seed'], method=method, k=k, protocol=protocol,
                tied_max_panels=int((~unique).sum()),
                top_pool=('inside' if best < 128 else 'outside') if unique.any() else '',
                top_pool_idx=(best if best < 128 else best - 128) if unique.any() else '',
                top_unique_wins=int(cnt[best]), n_panels=PANELS))
    means = mc[:, :2].mean(axis=-1)
    for (method, k, protocol), (n, f) in exact.items():
        means[CINDEX[method, 'max', k, protocol]] = [100 * n.mean(), 100 * f.mean()]
    return (mc, means, exact, dom)


def _budget(r):
    # Fixed IDs, no resplitting. The I arm for the large bank costs 156 images.
    rates = np.empty((len(RULES), len(BUDGET), 2))
    cut = np.empty((len(RULES), len(BUDGET)))
    predictions = {}
    for j, (method, proto) in enumerate(BUDGET):
        a = r[method]
        if method == 'small100':
            c = np.asarray(a['cal'])
        elif proto == 'I':
            c = np.asarray(a['outside'])[np.asarray(r['ref_idx'])]
        else:
            c = np.asarray(a['inside' if proto == 'R' else 'excluded'])[np.asarray(r['budget_idx'])]
        ts = thresholds(c)
        for l, rule in enumerate(RULES):
            t = ts[rule]
            pred = tuple(((np.asarray(a[k]) > t).astype(float) for k in ('normal', 'defect')))
            cut[l, j] = t
            rates[l, j] = [100 * x.mean() for x in pred]
            if rule == 'max':
                predictions[method, proto] = pred
    return (rates, cut, predictions)


def _scopes(records, seeds):
    full = np.arange(len(records)).reshape(len(GROUPS), len(ENCODERS), seeds)

    def spec(scope, idx, group='', enc='', seed=''):
        return (dict(scope=scope, group=group, enc=enc, seed=seed), np.asarray(idx).ravel())
    yield spec('overall', full)
    for i, g in enumerate(GROUPS):
        yield spec('group', full[i], group=g)
    for j, e in enumerate(ENCODERS):
        yield spec('encoder', full[:, j], enc=e)
        for s in range(seeds):
            yield spec('encoder_seed', full[:, j, s], enc=e, seed=s)
    for s in range(seeds):
        yield spec('seed', full[:, :, s], seed=s)
    for i, r in enumerate(records):
        yield spec('setting', [i], r['g'], r['enc'], r['seed'])


def _model(rows, scopes, mc, means, rates, cuts):
    """Produce paired curve, stability, contrast and budget tables."""
    for ids, sel in scopes:
        a = mc[sel].mean(axis=0)
        mu = means[sel].mean(axis=0)
        sim = a.mean(axis=-1)
        p05, p50, p95 = np.quantile(a, (0.05, 0.5, 0.95), axis=-1)
        for idx, (m, rule, k, p) in enumerate(CURVE):
            key = dict(**ids, method=m, rule=rule, k=k, protocol=p)
            fpr, rec = mu[idx]
            row = dict(**key, estimate='exact' if rule == 'max' else 'panel_mean', fpr_pct=fpr, recall_pct=rec,
                ba_pct=(100 + rec - fpr) / 2)
            for j, typ in enumerate(FIELDS):
                row.update({f'mc_{typ}_pct': sim[idx, j], f'mc_{typ}_p05_pct': p05[idx, j],
                    f'mc_{typ}_p50_pct': p50[idx, j], f'mc_{typ}_p95_pct': p95[idx, j]})
            rows['curves'].append(row)
            if ids['scope'] == 'setting':
                rows['stability'].append(dict(**key, threshold_mean=sim[idx, 2], threshold_p05=p05[idx, 2],
                    threshold_p50=p50[idx, 2], threshold_p95=p95[idx, 2], fpr_span90_pp=p95[idx, 0] - p05[idx,
                    0], recall_span90_pp=p95[idx, 1] - p05[idx, 1]))
        # Compare paired repeats before percentiles. k=0 is an independent panel
        # on the very same bank, not the earlier S4 between-bank comparator.
        contrast_rows = []
        differences = []
        for rule, k in itertools.product(RULES, KS):
            for m in SAMPLERS:
                ir = CINDEX[m, rule, k, 'R']
                ie = CINDEX[m, rule, k, 'E']
                iz = CINDEX[m, rule, 0, 'E']
                for label, l, r in (('R-E', ir, ie), ('E-I0', ie, iz), ('R-I0', ir, iz)):
                    d = mu[l] - mu[r]
                    contrast_rows.append(dict(**ids, method=m, rule=rule, k=k, contrast=label, fpr_pp=d[0],
                        recall_pp=d[1]))
                    differences.append(a[l, :2] - a[r, :2])
            gr, ge = (CINDEX['greedy10', rule, k, p] for p in ('R', 'E'))
            mr, me = (CINDEX['matched10', rule, k, p] for p in ('R', 'E'))
            d = mu[gr] - mu[ge] - (mu[mr] - mu[me])
            differences.append(a[gr, :2] - a[ge, :2] - (a[mr, :2] - a[me, :2]))
            contrast_rows.append(dict(**ids, method='greedy10-minus-matched10', rule=rule, k=k,
                contrast='interaction', fpr_pp=d[0], recall_pp=d[1]))
        diff = np.stack(differences)
        lo, med, hi = np.quantile(diff, (0.05, 0.5, 0.95), axis=-1)
        average = diff.mean(axis=-1)
        positive = (diff > 1e-10).mean(axis=-1) * 100
        below = (diff[:, 1] < -2 - 1e-10).mean(axis=-1) * 100
        for i, row in enumerate(contrast_rows):
            for j, field in enumerate(FIELDS):
                row.update({f'mc_{field}_pp': average[i, j], f'mc_{field}_p05_pp': lo[i, j],
                    f'mc_{field}_p50_pp': med[i, j], f'mc_{field}_p95_pp': hi[i, j],
                    f'mc_{field}_positive_pct': positive[i, j]})
            row['mc_recall_below_minus2_pct'] = below[i]
        rows['contrasts'].extend(contrast_rows)
        avg = rates[sel].mean(axis=0)
        for z, rule in enumerate(RULES):
            for j, (m, p) in enumerate(BUDGET):
                d = avg[z, j] - avg[z, 0]
                fpr, rec = avg[z, j]
                lim = cuts[sel[0], z, j] if ids['scope'] == 'setting' else ''
                rows['budget'].append(dict(**ids, method=m, protocol=p, rule=rule,
                    acquisition_n=156 if m != 'small100' and p == 'I' else 128,
                    bank_n=100 if m == 'small100' else 128, patch_n=10035 if m == 'greedy10' else 7840,
                    threshold=lim, fpr_pct=fpr, recall_pct=rec, ba_pct=(100 + rec - fpr) / 2,
                    delta_fpr_vs_small100_I_pp=d[0], delta_recall_vs_small100_I_pp=d[1]))


def _paired_inputs(ex, budget):
    """Record-level paired effects, indexed by image, in fractions."""
    effects = []
    for j, metric in enumerate(FIELDS):
        r = ex['greedy10', 28, 'R'][j]
        e = ex['greedy10', 28, 'E'][j]
        i = ex['greedy10', 0, 'R'][j]
        matched = ex['matched10', 28, 'R'][j] - ex['matched10', 28, 'E'][j]
        z = {'interaction': r - e - matched, 'greedy10_R-E': r - e, 'greedy10_E-I0': e - i,
            'greedy10_R-I0': r - i, 'matched10_R-E': matched}
        for m, p in BUDGET[1:]:
            z[f'budget_{m}_{p}-small100_I'] = budget[m, p][j] - budget['small100', 'I'][j]
        effects.append(z)
    return effects


def _paired(records, effects):
    """Conditional intervals. Collapse all repeated decisions within identity before resampling."""
    rows = []
    for j, metric in enumerate(FIELDS):
        rng = np.random.default_rng(BOOT_SEED + j)
        cols = list(effects[0][j])
        grouped = []
        for g in GROUPS:
            x = [np.stack([eff[j][key] for key in cols], axis=1) for r, eff in zip(records,
                effects) if r['g'] == g]
            grouped.append(np.mean(x, axis=0) * 100)
        gm = np.stack([x.mean(axis=0) for x in grouped])
        im = np.zeros((BOOT_REPS, len(cols)))
        for x in grouped:
            n = len(x)
            # Shared multiplicities preserve pairing across all settings and contrasts.
            counts = rng.multinomial(n, np.full(n, 1 / n), size=BOOT_REPS)
            im += np.einsum('bi,ij->bj', counts, x, optimize=False) / (n * len(GROUPS))
        grp = gm[rng.integers(len(GROUPS), size=(BOOT_REPS, len(GROUPS)))].mean(axis=1)
        il, iu = np.quantile(im, (0.025, 0.975), axis=0)
        gl, gu = np.quantile(grp, (0.025, 0.975), axis=0)
        macro = gm.mean(axis=0)
        micro = np.concatenate(grouped).mean(axis=0)
        omit = np.delete(gm, GROUPS.index('B'), axis=0).mean(axis=0)
        for h, key in enumerate(cols):
            rows.append(dict(metric=metric, contrast=key, rule='max', macro_pp=macro[h], image_low_pp=il[h],
                image_high_pp=iu[h], group_low_pp=gl[h], group_high_pp=gu[h], micro_pp=micro[h],
                without_B_pp=omit[h]))
    return rows


def _decision(rows, nseeds):
    primary = [r for r in rows['contrasts'] if r['rule'] == 'max' and r['k'] == 28]

    def collect(scope, field, contrast, metric):
        col = 'greedy10-minus-matched10' if contrast == 'interaction' else 'greedy10'
        return {str(r[field]): float(r[metric + '_pp']) for r in primary if r['scope'] == scope and r['contrast'] == contrast and (r['method'] == col)}
    ig = collect('group', 'group', 'interaction', 'fpr')
    ie = collect('encoder', 'enc', 'interaction', 'fpr')
    iss = collect('seed', 'seed', 'interaction', 'fpr')
    delta = collect('encoder', 'enc', 'E-I0', 'recall')
    main = next((r for r in rows['paired'] if r['metric'] == 'fpr' and r['contrast'] == 'interaction'))
    mu = float(main['macro_pp'])
    if not np.isclose(np.mean(list(ig.values())), mu, rtol=0, atol=1e-09):
        raise ValueError('Paired and aggregated estimates differ')
    # Guard against numerical noise at a true zero or exact margin.
    eps = 1e-10
    checks = dict(interaction_at_least_10pp=mu >= 10 - eps,
        seven_positive_groups=sum((x > eps for x in ig.values())) >= 7,
        both_encoders_positive=min(ie.values()) > eps,
        seed_consistency=sum((x > eps for x in iss.values())) >= max(1, nseeds - 1),
        recall_guard_per_encoder=min(delta.values()) >= -2 - eps)
    risk = all((v for k, v in checks.items() if k != 'recall_guard_per_encoder'))
    method = risk and checks['recall_guard_per_encoder']
    label = 'METHOD_CANDIDATE' if method else 'RISK_ONLY' if risk else 'STOP'
    verdict = 'TEST_ONLY' if nseeds == 1 else ('PROVISIONAL_' if nseeds == 3 else 'FULL_') + label
    return dict(verdict=verdict, nseeds=nseeds, scale='rates in %, differences and intervals in pp',
        primary='max, k=28, exact finite-pool expectation, (R-E)greedy10 minus (R-E)matched10 FPR',
        panels=PANELS, panel_seed=PANEL_SEED, bootstrap_reps=BOOT_REPS, bootstrap_seeds={'fpr': BOOT_SEED,
        'recall': BOOT_SEED + 1}, checks=checks, risk_pass=risk if nseeds > 1 else None,
        method_screen_pass=method if nseeds > 1 else None, interaction_pp=mu, interaction_pp_by_group=ig,
        interaction_pp_by_encoder=ie, interaction_pp_by_seed=iss, interaction_conditional=main,
        recall_E_minus_I0_pp_by_encoder=delta,
        interpretation='Internal screening only. Budget comparisons separate. No non-inferiority or production claim.')


def analyse(records, out):
    """Compute all results in a fixed order. Only the prespecified max screen drives verdict."""
    path = Path(out)
    path.mkdir(exist_ok=True, parents=True)
    (path / 'decision.json').unlink(missing_ok=True)
    records, seeds = _validate(records)
    rows = {k: [] for k in ('curves', 'stability', 'contrasts', 'budget', 'dominance')}
    panel_rows = []
    all_mc, all_means, all_rates, all_cuts, pairs = ([], [], [], [], [])
    for r in records:
        g, s = (r['g'], int(r['seed']))
        inn, ext = _panels(g, s, len(r['greedy10']['outside']))
        if r['enc'] == ENCODERS[0]:
            for i in range(PANELS):
                panel_rows.append(dict(group=g, seed=s, panel=i, inside_idx=' '.join(map(str, inn[i])),
                    outside_idx=' '.join(map(str, ext[i]))))
        mc, means, exact, dom = _sets(r, inn, ext)
        rates, cuts, pred = _budget(r)
        pairs.append(_paired_inputs(exact, pred))
        rows['dominance'].extend(dom)
        all_mc.append(mc)
        all_means.append(means)
        all_rates.append(rates)
        all_cuts.append(cuts)
    _model(rows, _scopes(records, seeds), np.stack(all_mc), np.stack(all_means), np.stack(all_rates),
        np.stack(all_cuts))
    rows['paired'] = _paired(records, pairs)
    decision = _decision(rows, seeds)
    _table(path / 'calibration.csv.gz', panel_rows)
    for name, data in rows.items():
        _table(path / (name + '.csv'), data)
    t = path / 'decision.json.part'
    t.write_text(json.dumps(decision, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    t.replace(path / 'decision.json')
    return decision


def selftest():
    """Tiny reference enumeration plus independent checks for all three thresholds."""
    inside = np.array([1.0, 3.0, 3.0, 28.0])
    outside = np.r_[np.arange(26), 27.0, 27.0]
    q = np.array([0.0, 26.0, 27.0, 28.0, 29.0])
    truth = np.mean([max(a + b) < q for a in itertools.combinations(inside,
        2) for b in itertools.combinations(outside, 26)], axis=0)
    np.testing.assert_allclose(expected_max_alarm(inside, outside, q, 2), truth)
    rr = thresholds(np.stack([np.arange(28), np.full(28, 5.0)]))
    for key, t in [('max', 27), ('q95', 26), ('mad', 13.5 + 3 * 1.4826 * 7)]:
        np.testing.assert_allclose(rr[key], [t, 5.0])
    # R and E agree at k=0. At k=28, only R alarms on the score of 1.
    pair = dict(inside=np.zeros(128), excluded=np.ones(128), outside=np.ones(30), normal=np.array([1.0]),
        defect=np.array([1.0, 2.0]))
    rec = dict(g='A', enc='res', seed=0, greedy10=pair, matched10=pair, equal7840=pair, small100={**pair,
        'cal': np.ones(28)}, budget_idx=np.arange(28), ref_idx=np.arange(28))
    mc, mu, _, _ = _sets(rec, *_panels('A', 0, 30))
    rates, _, _ = _budget(rec)
    for rule in RULES:
        for k in KS:
            for protocol in ('R', 'E'):
                ii = CINDEX['greedy10', rule, k, protocol]
                if protocol == 'E':
                    expected = [0.0, 50.0]
                elif rule == 'mad' and k == 14:
                    # Equal number of ones and zeroes, median and MAD are both 0.5.
                    expected = [0.0, 0.0]
                elif k >= {'max': 28, 'q95': 27, 'mad': 15}[rule]:
                    expected = [100.0, 100.0]
                else:
                    expected = [0.0, 50.0]
                np.testing.assert_allclose(mu[ii], expected)
                np.testing.assert_allclose(mc[ii, :2].mean(axis=1), expected)
        for j, (_, p) in enumerate(BUDGET):
            t = [100.0, 100.0] if p == 'R' else [0.0, 50.0]
            np.testing.assert_allclose(rates[RULES.index(rule), j], t)
    print('stats selftest PASS (finite-pool maximum, thresholds, ties and paired panels)', flush=True)
if __name__ == '__main__':
    selftest()
