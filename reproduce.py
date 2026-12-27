"""FabricLeak CPU score replay. Use python -B reproduce.py --out results."""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
STEPS = (
    'history', 'main_study', 'engineering', 'partition', 'source_controls',
    'panel_controls', 'directions', 'coupling', 'similarity',
)


def verify() -> None:
    manifest = ROOT / 'SHA256SUMS'
    files = {}
    for line in manifest.read_text(encoding='utf-8').splitlines():
        digest, rel = line.split('  ', 1)
        path = ROOT / rel
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Integrity check failed for {rel}")
        files[rel] = digest
    required = {'data/scores.zip', 'data/expected.csv', 'reproduce.py'}
    required.update(f'src/{step}.py' for step in STEPS)
    if not required.issubset(files):
        raise SystemExit('The package manifest is incomplete.')
    print(f"Verified {len(files)} files.", flush=True)


def unpack(target: Path) -> None:
    with ZipFile(ROOT / 'data/scores.zip') as archive:
        for entry in archive.infolist():
            name = PurePosixPath(entry.filename)
            if (len(name.parts) != 2 or name.parts[0] not in {'Data', 'jobs', 'ref'}
                    or '\\' in entry.filename or ':' in entry.filename or '..' in name.parts):
                raise ValueError(f'Unexpected archive entry {entry.filename}')
            destination = target.joinpath(*name.parts)
            destination.parent.mkdir(exist_ok=True)
            with archive.open(entry) as stream, destination.open('xb') as fp:
                shutil.copyfileobj(stream, fp)
    if len(list((target / 'jobs').glob('*.npz'))) != 100:
        raise ValueError('The replay requires 100 score sets.')


def check_results(out: Path) -> None:
    import pandas as pd
    tables = {}
    rows = []
    with (ROOT / 'data/expected.csv').open(encoding='utf-8', newline='') as fp:
        for row in csv.DictReader(fp):
            name = row['table']
            if name not in tables:
                tables[name] = pd.read_csv(out / name)
            value = float(tables[name].iloc[int(row['row'])][row['column']])
            if not math.isclose(value, float(row['expected']), abs_tol=1e-6, rel_tol=0):
                raise ValueError(f"Mismatch in {row['quantity']}: {value} vs {row['expected']}")
            rows.append(dict(row, reproduced=value))
    with (out / 'checks.csv').open('x', encoding='utf-8', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'PASS. All {len(rows)} numerical checks across {len(tables)} output tables agreed.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results'),
                        help='Output folder, which must not already exist.')
    parser.add_argument('--verify-only', action='store_true', help='Check file digests and exit.')
    args = parser.parse_args()
    if sys.version_info < (3, 10) or not __debug__:
        raise SystemExit('Use Python >=3.10 and leave assertions enabled.')
    verify()
    if args.verify_only:
        return
    import numpy as np
    import pandas as pd
    print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}.')
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f'{out.name} already exists. Choose a new folder with --out.')
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',
               PYTHONUTF8='1', PYTHONNOUSERSITE=env.get('PYTHONNOUSERSITE', ''))
    with TemporaryDirectory(prefix='score_replay_') as tmp:
        inputs = Path(tmp)
        unpack(inputs)
        out.mkdir(parents=True, exist_ok=False)
        for i, step in enumerate(STEPS, 1):
            print(f'[{i}/{len(STEPS)}] {step}', flush=True)
            subprocess.run([sys.executable, '-B', str(ROOT / 'src' / (step + '.py')),
                            str(inputs), str(out)], check=True, env=env)
        check_results(out)


if __name__ == '__main__':
    main()
