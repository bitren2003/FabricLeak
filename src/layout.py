"""Locked image identities and folds. Deliberately independent of the current GPU environment."""
from pathlib import Path
from functools import lru_cache
import csv
import json
import hashlib
import numpy as np
import sys
G = 'ABCEFGHIJK'
ENC = ('res', 'wide')
M = ('greedy10', 'matched10', 'equal7840', 'small100')
ROOT = Path(sys.argv[1]).resolve()
REF = ROOT / 'ref'
OUT = Path(sys.argv[2]).resolve()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(2 ** 20), b''):
            h.update(block)
    return h.hexdigest()


def csv_rows(p):
    with open(p, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.csv.part')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def save(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.json.part')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


@lru_cache(None)
def groups():
    r = csv_rows(REF / 'stitch_groups.csv')
    q = csv_rows(REF / 'queries.csv')
    s = csv_rows(REF / 'holdout.csv')
    require(len(r) == 10836 and len({x['pixel_hash'] for x in r}) == 10702, 'StitchingNet-Seg v5 manifest')
    conflict = {x['pixel_hash'] for x in r if x['mask_conflict'] != '0'}
    require(len(conflict) == 47, 'unexpected mask conflicts')
    alltest = {x['pixel_hash'] for x in r if x['split'] == 'test'}
    oldbank = {v for a in csv_rows(REF / 'banks.csv') for v in a['ids'].split()}
    newtest = {x['sha'] for x in s}
    require(not newtest & (oldbank | {x['sha'] for x in q}) and len(newtest) == len(s) == 163,
        'holdout overlap')
    result = {}
    used = set()
    for g in G:
        u = [a for a in r if a['fabric'] == g and a['pixel_hash'] not in conflict]
        train = {x['pixel_hash'] for x in u if x['split'] in ('train', 'val') and x['positive'] == '0'}
        safe = sorted(train - alltest)
        h = sorted((x['sha'] for x in s if x['group'] == g))
        d = sorted((x['sha'] for x in q if x['group'] == g and x['defect'] == '1'))
        c = {x['sha'] for x in q if x['group'] == g and x['defect'] == '0'}
        require(set(d) == {x['pixel_hash'] for x in u if x['split'] == 'test' and x['positive'] == '1'},
            g + ' defects')
        require(set(h) | c == {x['pixel_hash'] for x in u if x['split'] == 'test' and x['positive'] == '0'},
            g + ' normals')
        allids = set(safe + h + d) | c
        require(len(allids) == len(safe) + len(h) + len(d) + 28 and len(c) == 28 and (len(safe) >= 156) and (not allids & used) and (not set(h + d) & train),
            g + ' identity audit')
        used.update(allids)
        result[g] = {'safe': safe, 'H': h, 'D': d, 'oldcal': sorted(c)}
    require([sum((len(v[k]) for v in result.values())) for k in ['safe', 'H', 'D']] == [1789, 163, 1512],
        'population changed')
    return result


@lru_cache(None)
def oldbanks():
    return {(x['group'],
        int(x['seed'])): x['ids'].split() for x in csv_rows(REF / 'banks.csv') if x['arm'] == '0' and x['group'] in G}


def fold(g, s):
    r = groups()[g]
    # Extends the S3 arm-0 construction exactly, including ordering.
    rng = np.random.default_rng(4000 + 100 * ord(g) + s)
    a = rng.permutation(r['safe']).tolist()
    rng.permutation(r['oldcal'])
    order = rng.permutation(128)
    bank = [a[i] for i in order]
    if s < 3:
        require(bank == oldbanks()[g, s], f'{g}/{s}: S3 bank order mismatch')
    outside = sorted(set(a) - set(bank))
    rng = np.random.default_rng(np.random.SeedSequence([51041, ord(g), s]))
    idx = rng.permutation(128)[:28].tolist()
    ref = rng.permutation(len(outside))[:28].tolist()
    small = [v for i, v in enumerate(bank) if i not in idx]
    cal = [bank[i] for i in idx]
    require(len(set(small) | set(cal)) == 128 and len(small) == 100 and (len(outside) >= 28), 'budget mismatch')
    return dict(g=g, seed=s, bank=bank, outside=outside, small=small, cal=cal, budget_idx=idx, ref_idx=ref,
        normal=r['H'], defect=r['D'])


def keys(only=None):
    return sorted({h for g, v in groups().items() if only is None or only == g for k in ('safe', 'H',
        'D') for h in v[k]})


def digest(f):
    return hashlib.sha256(json.dumps(f, sort_keys=True).encode()).hexdigest()


def index_check(ix, nbank, num):
    require(ix.dtype.kind in 'iu' and ix.shape == (num,
        ) and (len(np.unique(ix)) == num) and (ix.min() >= 0) and (ix.max() < 784 * nbank),
        'selected indices invalid')
