"""Optional PyTorch check. All neural-network operations are in the original S5 engine."""
import os
import numpy as np


def compare(args, fold, frozen, pixel):
    if args.cpu:
        os.environ['S5_CPU'] = '1'
    try:
        import torch
        import torchvision
        import engine
    except ImportError as error:
        raise SystemExit('Neural inference requires a compatible torch and torchvision installation.') from error

    print('Torch', torch.__version__, 'torchvision', torchvision.__version__, 'device', engine.D)
    print('Setting', args.group, args.encoder, 'draw', args.draw, flush=True)
    engine.selftest()
    model = engine.model_for(args.encoder, args.weights / (args.encoder + '.pth'))
    atol = 2e-5
    rtol = .001 if engine.D == 'cuda' else .01
    print(f'Frozen score criterion: absolute error <= {atol} + {rtol} * abs(reference).')

    def features(identities):
        result = torch.empty((len(identities), 784, 1024), device=engine.D, dtype=torch.float32)
        for start in range(0, len(identities), args.batch):
            ids = identities[start:start + args.batch]
            encoded = engine.encode(model, [pixel(h) for h in ids])
            result[start:start + len(ids)].copy_(torch.from_numpy(encoded))
        return result

    def describe(method, key, got):
        expected = frozen[method + '_' + key][:len(got)].astype(np.float64)
        delta = np.abs(expected - got.astype(np.float64))
        limit = atol + rtol * np.abs(expected)
        passed = int(np.sum(delta <= limit))
        print(f'{method:10s} {key:8s} n={len(got):3d} within={passed:3d} '
              f'max_abs={delta.max():.8g} mean_abs={delta.mean():.8g} '
              f'max_error_over_limit={np.max(delta / limit):.6g}', flush=True)
        return passed == len(got)

    with torch.inference_mode():
        bank = features(fold['bank'])
        flat = bank.flatten(0, 1)
        limit = args.limit or None
        inside = bank[:limit]
        position = np.arange(len(inside))
        outsiders = {key: features(fold[key][:limit]) for key in ('outside', 'normal', 'defect')}
        methods = ('greedy10', 'matched10')
        archived = {m: frozen[m + '_idx'].astype(np.int64) for m in methods}

        def replay(indices):
            checks = []
            for m, ix in indices.items():
                memory = flat[torch.as_tensor(ix, device=engine.D, dtype=torch.long)]
                raw, excluded = engine.score(inside, memory, ix // 784, position)
                checks.extend([describe(m, 'inside', raw), describe(m, 'excluded', excluded)])
                for role, query in outsiders.items():
                    checks.append(describe(m, role, engine.score(query, memory)[0]))
                del memory
            return all(checks)

        print('Frozen selection indices, reference check')
        ok = replay(archived)
        if args.reselect:
            print('Fresh selection, diagnostic only. Frozen indices remain the reference.', flush=True)
            greedy = engine.select(flat, 4100 + args.draw, 10035)
            result = {'greedy10': greedy, 'matched10': engine.matched(greedy, 128, args.draw)}
            for method, ix in result.items():
                ref = archived[method]
                positions = np.count_nonzero(ix != ref)
                common = np.intersect1d(ix, ref).size
                print(f'{method} changed positions={positions}/{len(ref)} shared patch IDs={common}/{len(ref)}')
            replay(result)
    if not ok:
        raise SystemExit('Frozen-index scores outside tolerance. Inspect model, image order and precision.')
    print('PASS. All checked frozen-index scores fell within tolerance.')


