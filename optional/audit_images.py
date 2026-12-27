"""Audit raw S5 inputs or check frozen scores from original images using the S5 PyTorch engine."""
import argparse
from collections import defaultdict
import csv
import hashlib
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image
import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = 'b8c61018d9fce67e29ee07680f31b2091d58f72436d59cbfd291b1a73f2d5964'
MODELS = {
    'res': 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec',
    'wide': '95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_file(path, expected):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    require(digest.hexdigest() == expected, f'SHA-256 mismatch for {path.name}')
    print(path.name, 'SHA-256 verified.', flush=True)


def load_layout(root, tmp, scores):
    """Run the same fold builder used by the CPU replay, without writing to the repository."""
    (tmp / 'ref').mkdir()
    for name in ['stitch_groups', 'holdout', 'queries', 'banks']:
        path = 'ref/' + name + '.csv'
        (tmp / path).write_bytes(scores.read(path))
    original = sys.argv
    try:
        sys.argv = ['layout.py', str(tmp), str(tmp)]
        sys.path.insert(0, str(root / 'src'))
        import layout
    finally:
        sys.argv = original
        sys.path.pop(0)
    layout.groups()
    return layout


def photo_index(photos):
    paths = sorted(s for s in photos.namelist() if '/image/' in s and s.lower().endswith('.jpg'))
    index = {Path(s).stem: s for s in paths}
    require(len(index) == len(paths) == 10836, 'Unexpected photograph inventory')
    return index


def image(photos, path, mode):
    with Image.open(BytesIO(photos.read(path))) as im:
        require(im.size == (224, 224), 'Unexpected dimensions for ' + path)
        return im.convert(mode)


def audit_images(photos, index, layout):
    splits = {}
    for split in ['train', 'val', 'test']:
        for name in photos.read('splits/' + split + '.txt').decode().split():
            require(name not in splits, 'Duplicate split assignment')
            splits[name] = split
    require(set(splits) == set(index), 'Split coverage differs')
    groups = defaultdict(list)
    records = []
    for name, path in index.items():
        rgb = image(photos, path, 'RGB')
        mask = image(photos, path.replace('/image/', '/mask/')[:-4] + '.png', 'L')
        pixel = hashlib.sha256(rgb.tobytes()).hexdigest()
        label = hashlib.sha256(mask.tobytes()).hexdigest()
        row = [name, name[0], name.split('_')[1], splits[name], pixel, label, int(mask.getbbox() is not None)]
        groups[pixel].append(row)
        records.append(row)
    with (layout.REF / 'stitch_groups.csv').open(encoding='utf-8-sig', newline='') as fp:
        reader = csv.reader(fp)
        next(reader)
        for row, frozen in zip(records, reader, strict=True):
            g = groups[row[4]]
            extra = [len(g), int(len({x[3] for x in g}) > 1), int(len({x[5] for x in g}) > 1), g[0][0]]
            require(list(map(str, row + extra)) == frozen, 'Inventory mismatch for ' + row[0])
    print(f'Verified {len(records)} photographs, masks and split assignments, {len(groups)} RGB identities.',
          flush=True)


def job(scores, layout, fold, enc):
    name = f"jobs/{fold['g']}_{enc}_{fold['seed']}.npz"
    with np.load(BytesIO(scores.read(name)), allow_pickle=False) as blob:
        data = dict(blob)
    for method in layout.M:
        small = method == 'small100'
        layout.index_check(data[method + '_idx'], 100 if small else 128,
                           10035 if method in layout.M[:2] else 7840)
        fields = ['normal', 'defect'] + (['cal'] if small else ['inside', 'excluded', 'outside'])
        for role in fields:
            arr = data[method + '_' + role]
            count = len(fold['bank' if role in ('inside', 'excluded') else role])
            require(arr.shape == (count,) and np.all(np.isfinite(arr)) and np.all(arr >= 0),
                    f'{name}: invalid {method} {role}')
        if not small:
            require((data[method + '_inside'] <= data[method + '_excluded']).all(), 'Exclusion decreased score')
    greedy = data['greedy10_idx']
    np.testing.assert_array_equal(greedy[:7840], data['equal7840_idx'])
    np.testing.assert_array_equal(np.bincount(greedy // 784, minlength=128),
                                  np.bincount(data['matched10_idx'] // 784, minlength=128))
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=HERE.parent, help='Root of the score replay repository')
    p.add_argument('--images', type=Path, required=True, help='Original archive, version 5')
    p.add_argument('--weights', type=Path, required=True, help='Folder containing res.pth and/or wide.pth')
    p.add_argument('--group', choices=list('ABCEFGHIJK'), default='A')
    p.add_argument('--encoder', choices=['res', 'wide'], default='res')
    p.add_argument('--draw', type=int, choices=range(5), default=0)
    p.add_argument('--limit', type=int, default=2, help='First n per role in fold order, 0 for all')
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--cpu', action='store_true', help='Force PyTorch CPU')
    options = p.add_mutually_exclusive_group()
    options.add_argument('--verify-inputs', action='store_true', help='Audit all inputs without PyTorch')
    options.add_argument('--reselect', action='store_true', help='Also report new index and score differences')
    args = p.parse_args()
    if args.batch <= 0 or args.limit < 0:
        p.error('Specify a positive batch size and a nonnegative limit.')
    root = args.repo.resolve()
    manifest = dict(reversed(line.split('  ', 1)) for line in (root / 'SHA256SUMS').read_text().splitlines())
    for rel in ('data/scores.zip', 'src/layout.py'):
        check_file(root / rel, manifest[rel])
    check_file(args.images, ARCHIVE)
    for enc in (MODELS if args.verify_inputs else [args.encoder]):
        check_file(args.weights / (enc + '.pth'), MODELS[enc])
    with TemporaryDirectory() as tmp, ZipFile(args.images) as photos, ZipFile(root / 'data/scores.zip') as scores:
        layout = load_layout(root, Path(tmp), scores)
        index = photo_index(photos)
        if args.verify_inputs:
            audit_images(photos, index, layout)
            for g in layout.G:
                for s in range(5):
                    fold = layout.fold(g, s)
                    for enc in layout.ENC:
                        job(scores, layout, fold, enc)
            print('PASS. Verified 50 folds, 100 jobs, 400 index vectors and associated score structures.')
            print('No neural inference or patch selection was performed.')
        else:
            from infer import compare
            fold = layout.fold(args.group, args.draw)
            data = job(scores, layout, fold, args.encoder)
            by_hash = {r['pixel_hash']: index[r['example_id']] for r in layout.csv_rows(layout.REF / 'stitch_groups.csv')}

            def pixel(h):
                rgb = image(photos, by_hash[h], 'RGB')
                require(hashlib.sha256(rgb.tobytes()).hexdigest() == h, 'RGB hash mismatch')
                return np.asarray(rgb)
            compare(args, fold, data, pixel)


if __name__ == '__main__':
    main()
