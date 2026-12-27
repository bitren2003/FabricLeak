"""Sharp marginal bounds when the two uniform panel draws can be dependent."""
from layout import ROOT
from layout import OUT
from math import comb
from collections import Counter
from collections import deque
import numpy as np
import pandas as pd
out = OUT / 'diagnostics'
out.mkdir(exist_ok=True)


def maxflow(l, r, events):
    """Maximum mass on a bipartite event, scaled to an integer product denominator."""
    h, w = (len(l), len(r))
    src, dst = (h + w, h + w + 1)
    adj = [[] for _ in range(dst + 1)]

    def link(i, j, capacity):
        adj[i].append([j, capacity, len(adj[j])])
        adj[j].append([i, 0, len(adj[i]) - 1])
    tot = sum(l) * sum(r)
    for i, val in enumerate(l):
        link(src, i, val * sum(r))
    for j, val in enumerate(r):
        link(h + j, dst, val * sum(l))
    for i, j in zip(*np.where(events)):
        link(int(i), h + int(j), tot)

    def dfs(i, budget):
        if i == dst:
            return budget
        while cur[i] < len(adj[i]):
            arc = adj[i][cur[i]]
            j, cap, rev = arc
            if cap > 0 and depth[j] == depth[i] + 1:
                take = dfs(j, min(budget, cap))
                if take:
                    arc[1] -= take
                    adj[j][rev][1] += take
                    return take
            cur[i] += 1
        return 0
    flow = 0
    while True:
        depth = [-1] * len(adj)
        depth[src] = 0
        q = deque([src])
        while q:
            i = q.popleft()
            for j, cap, _ in adj[i]:
                if cap and depth[j] < 0:
                    q.append(j)
                    depth[j] = depth[i] + 1
        if depth[dst] < 0:
            # Min cut from the reachable set on the terminal residual graph.
            cut = sum((val * sum(r) for i, val in enumerate(l) if depth[i] < 0))
            cut += sum((val * sum(l) for j, val in enumerate(r) if depth[h + j] >= 0))
            assert cut == flow
            return flow
        cur = [0] * len(adj)
        while (amount := dfs(src, tot)):
            flow += amount


def atoms(v, n, d):
    state = Counter()
    for j, t in enumerate(np.sort(v)[27:], start=28):
        state[int((n > t).sum()), int((d > t).sum())] += comb(j - 1, 27)
    assert sum(state.values()) == comb(len(v), 28)
    f, t = zip(*state.keys())
    return (list(state.values()), np.array(f), np.array(t))


def solve(a, b, event):
    denom = sum(a) * sum(b)
    high = maxflow(a, b, event)
    low = denom - maxflow(a, b, ~event)
    base = sum((a[i] * b[j] for i, j in zip(*np.where(event))))
    assert 0 <= low <= base <= high <= denom
    return [100 * x / denom for x in [low, base, high]]


def run(root, output):
    rows = []
    for f in sorted((root / 'jobs').glob('*.npz')):
        g, e, s = f.stem.split('_')
        with np.load(f, allow_pickle=False) as z:
            n, d = (z['greedy10_normal'], z['greedy10_defect'])
            a, u, v = atoms(z['greedy10_excluded'], n, d)
            b, y, x = atoms(z['greedy10_outside'], n, d)
        same = u[:, None] == y
        gap = 100 * (v[:, None] - x)
        for label, event in [('loss', gap < -2 * len(d)), ('same_and_loss', same & (gap < -2 * len(d))),
            ('same_and_gain', same & (gap > 2 * len(d))), ('same_and_change', same & (abs(gap) > 2 * len(d)))]:
            rows.append([g, e, int(s), label, *solve(a, b, event)])
    data = pd.DataFrame(rows, columns=['group', 'enc', 'draw', 'event', 'minimum', 'independent', 'maximum'])
    assert len(data) == 400
    ref = pd.read_csv(output / 'joint.csv').sort_values(['group', 'model', 'draw'])
    np.testing.assert_allclose(data[data.event == 'same_and_loss'].independent, ref.EI_same_loss, rtol=0,
        atol=1e-08)
    data.to_csv(output / 'coupling_settings.csv', index=False, float_format='%.10f')
    avg = data.groupby('event')[['minimum', 'independent', 'maximum']].mean()
    avg.to_csv(output / 'coupling_bounds.csv', float_format='%.10f')
    print(avg)
run(ROOT, out)
