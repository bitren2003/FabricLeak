"""Check all eight plotting tables against public score replay, optionally render.

From the repository root after running reproduce.py:
    python -B figures/from_replay.py --results results
    python -B figures/from_replay.py --results results --out artwork
    python -B figures/from_replay.py --results results --out with_cases --archive /path/to/stitch.zip

The first command checks numerical inputs without importing Matplotlib. The
others also render fresh figures from the recomputed tables in a new directory.
"""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

if __package__:
    from .four_series import figure2_values
else:
    from four_series import figure2_values

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / 'data'


def check_positions_and_ratios(z, results):
    """Figures 1 and 3. Check capacities and rebuild the position and ratio arrays."""
    methods = ['greedy10', 'matched10']
    ratios = {m: [] for m in methods}
    counts = {m: np.zeros(784, dtype=np.int64) for m in methods}
    jobs = sorted(k for k in z.namelist() if k.startswith('jobs/') and k.endswith('.npz'))
    assert len(set(jobs)) == len(jobs) == 100
    for path in jobs:
        with np.load(BytesIO(z.read(path)), allow_pickle=False) as job:
            # Figure 1. Verify the drawn 100 + 28 and 128 source designs.
            assert job['small100_cal'].size == 28
            for name, sources, n in [('small100',100,7840), ('equal7840',128,7840),
                                     ('greedy10',128,10035), ('matched10',128,10035)]:
                ix = job[name + '_idx']
                assert len(ix) == n and ix.min() >= 0 and ix.max() < sources * 784
            # Figure 1(a) pairs the two selections within every source image.
            greedy = np.bincount(job['greedy10_idx'] // 784, minlength=128)
            matched = np.bincount(job['matched10_idx'] // 784, minlength=128)
            np.testing.assert_array_equal(greedy, matched, err_msg=path)
            for m in methods:
                # The flat index has a source major axis and row-major patch grid.
                counts[m] += np.bincount(job[m + '_idx'] % 784, minlength=784)
                direct = job[m + '_inside'].astype(float)
                excluded = job[m + '_excluded'].astype(float)
                assert len(direct) == len(excluded) == 128
                assert np.all((direct <= excluded) & (excluded > 0))
                ratios[m].extend(direct / excluded)
    pos = pd.read_csv(results / 'diagnostics/spatial_density.csv')
    for m in methods:
        grid = pos[pos.method == m].pivot(index='row', columns='col', values='count')
        np.testing.assert_array_equal(grid.to_numpy(), counts[m].reshape(28,28))
    return (pos[['method','row','col','count']],
            pd.DataFrame({m:np.sort(values) for m, values in ratios.items()}))


def recover_cases(z, diag):
    """Figure 6. Reapply the case selection rule to 38 trajectories, then rescore margins."""
    ledger = pd.read_csv(diag / 'budget_pairs.csv.gz', dtype={'label':str})
    rows = ledger.loc[(ledger.group == 'I') & (ledger.enc == 'res') &
                      ledger.label.isin(['01','02'])]
    outcomes = rows.pivot(index='id', columns=['bank','draw'], values='outcome')
    assert outcomes.shape == (38,10) and not outcomes.isna().any().any()
    lost = outcomes['greedy10'][[2,3]].eq('loss').all(axis=1)
    stable = outcomes.eq('same_hit').all(axis=1)
    assert lost.sum() == stable.sum() == 4
    ids = [min(k for k in mask[mask].index if k.startswith(prefix))
           for prefix in ('I_01_', 'I_02_') for mask in (lost, stable)]

    # Keep public archive paths, labels and mask sizes only. plate.py checks sizes
    # against decoded masks. Hashes here are pulled from the score archive.
    info = pd.read_csv(REFERENCE / 'cases.csv', usecols=['id','label','file','mask','mask_pixels'])
    result = info.set_index('id').loc[ids].copy()
    meta = pd.read_csv(z.open('ref/stitch_groups.csv'), dtype=str).set_index('id').loc[ids]
    assert meta.group_size.eq('1').all() and meta.split.eq('test').all()
    assert meta.label.map({'01':'Skipped stitch','02':'Broken stitch'}).equals(result.label)
    result['image_sha256'] = meta.pixel_hash
    result['mask_sha256'] = meta.mask_hash
    result['draw'] = 3
    query = pd.read_csv(z.open('ref/queries.csv'))
    hashes = sorted(query.loc[(query.group == 'I') & query.defect.eq(1), 'sha'])
    ix = [hashes.index(h) for h in meta.pixel_hash]
    chosen = np.random.default_rng(np.random.SeedSequence([51041, ord('I'), 3])).permutation(128)[:28]
    with np.load(BytesIO(z.read('jobs/I_res_3.npz')), allow_pickle=False) as job:
        assert len(hashes) == len(job['small100_defect']) == 132
        result['reserve_score'] = job['small100_defect'][ix].astype(float)
        result['reserve_threshold'] = float(job['small100_cal'].max())
        result['reuse_score'] = job['greedy10_defect'][ix].astype(float)
        result['reuse_threshold'] = float(job['greedy10_excluded'][chosen].max())
    view = rows.loc[(rows.draw == 3) & (rows.bank == 'greedy10')].set_index('id').loc[ids]
    assert view.sha.equals(meta.pixel_hash)
    for col in ['reserve_score','reserve_threshold','reuse_score','reuse_threshold']:
        # The ledger stores some float32 columns as short decimal strings.
        # Round-trip these fields to their original precision before comparison.
        np.testing.assert_array_equal(result[col].astype(np.float32), view[col].astype(np.float32))
    return result.reset_index()


def recover(scores, results):
    diag = results / 'diagnostics'
    s5 = results / 's5'
    with ZipFile(scores) as source:
        positions, ratios = check_positions_and_ratios(source, results)
        cases = recover_cases(source, diag)

    print('PASS matched patch counts (100 banks x 128 sources)')
    # Figure 2. Keep the entire selector x rule x reuse-count grid.
    rates = pd.read_csv(s5 / 'max_source.csv')
    mix = rates[['method', 'protocol', 'k', 'fpr_pct', 'outside_max_prob']]
    values = figure2_values(mix)
    # Cross-check against the main analysis, which computes paired contrasts
    # before the per-series CSV rounding. Neither table is rounded for display here.
    contrasts = pd.read_csv(s5 / 'interaction.csv')
    use = ((contrasts.scope == 'overall') & (contrasts.rule == 'max') &
           (contrasts.contrast == 'interaction') &
           (contrasts.method == 'greedy10-minus-matched10'))
    ref = contrasts[use].sort_values('k')
    np.testing.assert_array_equal(ref.k, values.k)
    np.testing.assert_allclose(ref.fpr_pp, values.delta_pp, atol=5e-10, rtol=0)
    print('PASS all eight interactions against s5/interaction.csv')

    # Figure 4. The sum of the four all-query contributions must recover the
    # interaction in the independently computed full-reuse table.
    parts = pd.read_csv(diag / 'partition_detail.csv')
    settings = pd.read_csv(s5 / 'settings.csv').rename(columns={'enc':'model','seed':'draw'})
    keys = ['group','model','draw']
    wide = parts.pivot(index=keys, columns='cell', values='contribution')
    settings = settings.set_index(keys).sort_index()
    assert len(wide) == len(settings) == 100 and wide.index.equals(settings.index)
    np.testing.assert_allclose(wide.sum(axis=1), settings.fpr_pp_interaction, rtol=0, atol=1e-8)
    wide['recall_change_pp'] = settings['recall_pp_E-I0']

    # Figure 5 uses different groups and verification set sizes in its two panels.
    pairs = pd.read_csv(diag / 'direction_and_margin.csv')
    use = (pairs['subset']=='All') & (pairs.selector=='greedy10') & pairs.tolerance_pp.eq(2)
    directions = pairs.loc[use, ['comparison','hidden_loss','hidden_gain']]
    visibility = pd.read_csv(diag / 'visibility_summary.csv')
    use = visibility.min_n.eq(11) & visibility.r.ne('all')
    assert visibility.loc[use, 'groups'].eq(9).all()
    verification = visibility.loc[use, ['pair','r','joint']].copy()
    verification['r'] = verification.r.astype(int)
    return dict(composition=mix, Fig2_values=values, positions=positions, sorted_ratios=ratios,
                settings=wide.reset_index(), directions=directions,
                verification=verification, cases=cases)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--scores', type=Path, default=HERE.parent / 'data/scores.zip')
    parser.add_argument('--results', type=Path, default=HERE.parent / 'results')
    parser.add_argument('--out', type=Path, help='New folder for regenerated data and figures')
    parser.add_argument('--archive', type=Path, help='Original StitchingNet-Seg ZIP to render Fig. 6')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run with assertions enabled.')
    if args.archive and not args.out:
        parser.error('--archive requires --out')
    if args.out and args.out.exists():
        parser.error('Choose a new directory for --out.')
    tables = recover(args.scores, args.results)
    for name, table in tables.items():
        expected = pd.read_csv(REFERENCE / f'{name}.csv', float_precision='round_trip')
        assert not table.isna().any().any()
        pd.testing.assert_frame_equal(table.reset_index(drop=True), expected,
                                      check_names=False, check_exact=False, atol=1e-10, rtol=0)
        print(f'PASS {name} ({len(table):,} rows)')
    if args.out:
        import plot
        plot.DATA = args.out / 'data'
        plot.OUT = args.out / 'export'
        plot.DATA.mkdir(parents=True)
        plot.OUT.mkdir()
        for name, table in tables.items():
            table.to_csv(plot.DATA / f'{name}.csv', index=False, float_format='%.16g')
        for draw in [plot.fig1, plot.fig2, plot.fig3, plot.fig4, plot.fig5]:
            draw()
        if args.archive:
            from plate import plate
            with ZipFile(args.archive) as source:
                plate(source)
        else:
            print('Fig. 6 scores verified. To render the image plate, also supply --archive.')


if __name__ == '__main__':
    main()
