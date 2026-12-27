"""S5 decision screens and per-identity statistics from the archived report code."""
from collections import defaultdict
import numpy as np
import stats
from layout import ENC
from layout import REF
from layout import csv_rows
from layout import write_csv
from layout import fold
from layout import require
from layout import save


def extra_tables(records, path):
    near = {r['query_sha']: r for r in csv_rows(REF / 'near.csv')}
    names = {r['pixel_hash']: r['example_id'] for r in csv_rows(REF / 'stitch_groups.csv')}
    dom = csv_rows(path / 'dominance.csv')
    for row in dom:
        f = fold(row['group'], int(row['seed']))
        pool = 'bank' if row['top_pool'] == 'inside' else 'outside'
        h = f[pool][int(row['top_pool_idx'])] if row['top_pool'] else ''
        row.update(top_sha=h, top_id=names.get(h, ''))
    write_csv(path / 'dominance.csv', dom)
    effects = defaultdict(list)
    defects = []
    for r in records:
        g, s, e = (r['g'], r['seed'], r['enc'])
        f = fold(g, s)
        _, _, pr = stats._budget(r)
        for j, role in enumerate(['normal', 'defect']):
            ids = f[role]
            data = {}
            for m in stats.SAMPLERS:
                a = r[m]
                for lab, k, key in (('I0', 0, 'inside'), ('R', 28, 'inside'), ('E', 28, 'excluded')):
                    data[m + '_' + lab] = 100 * stats.expected_max_alarm(a[key], a['outside'], a[role], k)
            for (m, p), v in pr.items():
                data['budget_' + m + '_' + p] = 100 * v[j]
            data['interaction_pp'] = data['greedy10_R'] - data['greedy10_E'] - data['matched10_R'] + data['matched10_E']
            data['E_minus_I0_pp'] = data['greedy10_E'] - data['greedy10_I0']
            data['budget_E_minus_small100_I_pp'] = data['budget_greedy10_E'] - data['budget_small100_I']
            effects[g, role].append(np.stack(list(data.values()), axis=1))
            if role == 'defect':
                labels = np.array([near[v]['query_id'].split('_')[1] for v in ids])
                cells = [('all', np.ones(len(ids), bool))] + [(lab,
                    labels == lab) for lab in sorted(set(labels))]
                if g == 'I':
                    cells.append(('01+02', np.isin(labels, ['01', '02'])))
                for lab, mask in cells:
                    if lab == '01+02':
                        require(mask.sum() == 38, 'jacquard labels')
                    row = dict(group=g, enc=e, seed=s, label=lab, n_id=int(mask.sum()))
                    row.update({k if k.endswith('_pp') else k + '_pct': v[mask].mean() for k,
                        v in data.items()})
                    defects.append(row)
    write_csv(path / 'defects.csv', defects)
    details = []
    for (g, role), arrays in effects.items():
        ids = fold(g, 0)[role]
        vals = np.mean(arrays, axis=0)
        for h, v in zip(ids, vals):
            row = dict(group=g, role=role, sha=h, id=near[h]['query_id'],
                nearest_reference=near[h]['reference_id'], rmse=near[h]['rmse'])
            row.update({k if k.endswith('_pp') else k + '_pct': num for k, num in zip(data.keys(), v)})
            details.append(row)
    write_csv(path / 'identities.csv', details)
    return defects


def screen(path, decision, defects):
    budget = csv_rows(path / 'budget.csv')

    def row(m, p, enc=''):
        return next((b for b in budget if b['method'] == m and b['protocol'] == p and (b['rule'] == 'max') and (b['scope'] == ('encoder' if enc else 'overall')) and (b['enc'] == enc)))

    def diff(m, enc):
        b = row(m, 'E', enc)
        return [float(b['delta_' + x + '_vs_small100_I_pp']) for x in ('fpr', 'recall')]
    tests = {}
    err = 1e-10
    for m in ('greedy10', 'equal7840'):
        delta = {e: diff(m, e) for e in ENC}
        ok = all((x <= 2 + err and y >= -2 - err for x, y in delta.values()))
        x, y = diff(m, '')
        tests[m] = dict(per_encoder_delta_fpr_recall_pp=delta, macro_delta_fpr_recall_pp=[x, y], guard=ok,
            meaningful_gain=x <= -1 + err or y >= 1 - err)
    jac = [c for c in defects if c['group'] == 'I' and c['label'] == '01+02']
    alert = {}
    for field in ('E_minus_I0_pp', 'budget_E_minus_small100_I_pp'):
        alert[field] = {}
        for e in ENC:
            vals = [c[field] for c in jac if c['enc'] == e]
            require(len(vals) == decision['nseeds'], 'jacquard')
            alert[field][e] = dict(mean_pp=float(np.mean(vals)),
                seeds_worse_than_minus2=int(sum((v < -2 - err for v in vals))))

    def flagged(key):
        return any((2 * a['seeds_worse_than_minus2'] > decision['nseeds'] for a in alert[key].values()))
    candidate = bool(decision['method_screen_pass'] and (not flagged('E_minus_I0_pp')))
    budget_ok = bool(candidate and all((t['guard'] and t['meaningful_gain'] for t in tests.values())) and (not flagged('budget_E_minus_small100_I_pp')))
    label = 'STOP' if not decision['risk_pass'] else 'RISK_ONLY' if not candidate else 'RISK_AND_BUDGET_CANDIDATE' if budget_ok else 'RISK_AND_METHOD_CANDIDATE'
    ret = dict(action=('PROVISIONAL_' if decision['nseeds'] == 3 else 'FULL_') + label,
        primary_screen=decision['verdict'], method_candidate_after_jacquard=candidate,
        budget_candidate=budget_ok, budget_checks=tests, jacquard_38=alert,
        note='Exploratory internal screens. No proof of equivalence, deployment readiness or batch independence.')
    save(path / 'budget_screen.json', ret)
    return (ret, row)
