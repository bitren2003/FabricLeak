"""Independent check of anchor comparisons, split overlap and patch positions.

Run with assertions enabled. The argument is FabricLeak v1.0.1 data/scores.zip.
The script reads archived scores and indices only. No neural inference is run.
"""
import argparse
from collections import Counter, defaultdict
from io import BytesIO
from itertools import permutations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def folds(pool, old_calibrators, group):
    banks, outside = [], []
    for seed in range(5):
        rng = np.random.default_rng(4000 + 100 * ord(group) + seed)
        selected = rng.permutation(pool)[:128]
        rng.permutation(old_calibrators)  # Preserve S3 ordering, discard the result.
        bank = list(rng.permutation(selected))
        banks.append(bank)
        outside.append(sorted(set(pool).difference(bank)))
    return banks, outside


def audit(archive):
    def load(name):
        with archive.open(f"ref/{name}.csv") as source:
            return pd.read_csv(source, dtype=str)

    inventory = load("stitch_groups")
    queries, holdout = load("queries"), load("holdout")
    test = set(inventory.loc[inventory.split == "test", "pixel_hash"])
    group_means = []
    switches, anchor_sizes = [], []
    total_comparisons, targets, total_pool = 0, 0, 0
    ring, positions = Counter(), Counter()
    for g in sorted(inventory.fabric.unique()):
        normal = inventory[(inventory.fabric == g) & (inventory.positive == "0") &
                           (inventory.mask_conflict == "0")]
        overlap = set(normal.loc[normal.split == "train", "pixel_hash"]) & test
        pool = sorted(set(normal.loc[normal.split != "test", "pixel_hash"]) - test)
        print(g, "train/test hits", len(overlap), "eligible", len(pool))
        if g == "D":
            assert len(pool) == 78
            continue
        assert len(overlap) == int(g == "C")
        old_cal = sorted(queries.loc[(queries.group == g) & (queries.defect == "0"), "sha"])
        assert len(old_cal) == 28 and overlap.issubset(old_cal)
        assert not (overlap & set(holdout.sha))
        if overlap:
            print("Shared identity", normal.loc[normal.pixel_hash.isin(overlap), "id"].tolist())
        total_pool += len(pool)
        banks, outside = folds(pool, old_cal, g)
        for target in pool:
            n = sum(target in bank for bank in banks)
            if 0 < n < 5:
                switches.append(n * (5 - n))
        for encoder in ("res", "wide"):
            scores = []
            for i in range(5):
                with np.load(BytesIO(archive.read(f"jobs/{g}_{encoder}_{i}.npz"))) as data:
                    scores.append(tuple(data["greedy10_" + k] for k in ("inside", "excluded", "outside")))
                    for selector in ("greedy10", "matched10"):
                        row, col = divmod(data[selector + "_idx"] % 784, 28)
                        depth = np.minimum.reduce([row, 27 - row, col, 27 - col])
                        ring[selector] += int((depth == 1).sum())
                        positions[selector] += len(row)
            per_target = defaultdict(list)
            for i, j in permutations(range(5), 2):
                anchors = sorted(set(outside[i]).intersection(outside[j]))
                role_change = sorted(set(banks[i]).intersection(outside[j]))
                anchor_sizes.append(len(anchors))
                targets += len(role_change)
                total_comparisons += len(role_change) * len(anchors)
                a_i = scores[i][2][[outside[i].index(x) for x in anchors]]
                a_j = scores[j][2][[outside[j].index(x) for x in anchors]]
                for target in role_change:
                    k, u = banks[i].index(target), outside[j].index(target)
                    per_target[target].append([(a_i > scores[i][0][k]).mean(),
                                               (a_i > scores[i][1][k]).mean(),
                                               (a_j > scores[j][2][u]).mean()])
            # Both encoders have the same targets and draw pairs in each group.
            group_means.append(np.mean([np.mean(v, axis=0) for v in per_target.values()], axis=0))
    stats = (min(anchor_sizes), float(np.median(anchor_sizes)), max(anchor_sizes))
    means = np.mean(group_means, axis=0) * 100
    print("Switch counts per identity", dict(Counter(switches)))
    print("Pairs of banks incl. encoder", len(anchor_sizes), "anchors (min, median, max)", stats)
    print("Target comparisons", targets, "anchor comparisons per condition", total_comparisons)
    print("Greedy direct, excluded, outside (%)", means)
    assert total_pool == 1789 and Counter(switches) == {4: 702, 6: 723}
    assert stats == (3, 13, 37) and (targets, total_comparisons) == (14292, 243876)
    np.testing.assert_allclose(means, [94.32694586, 35.82557041, 48.77079509], rtol=0, atol=1e-7)
    assert ring == {"greedy10": 255317, "matched10": 128753}
    for selector in ring:
        assert positions[selector] == 1003500
        print(selector, "second-ring patches / all patches", ring[selector], positions[selector],
              "share (%)", 100 * ring[selector] / positions[selector])
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    if not __debug__:
        parser.error("Keep assertions enabled.")
    parser.add_argument("scores", type=Path)
    with ZipFile(parser.parse_args().scores) as archive:
        audit(archive)
