#!/usr/bin/env python3
"""Step 2: the primary coverage contrast under original, scilpy alpha 0.5 and DIPY CCI filters.

Measurement, resampling and summary functions are imported unchanged from the
coverage extension, so the filter is the only thing that differs. See SPEC.md
and SPEC_AMENDMENT_1.md.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parents[1]
R = HERE.parent
EXT = R / 'coverage_extension_2026-12-09'
sys.path.insert(0, str(EXT / 'scripts'))
import ext_common as X  # noqa: E402
from ext_common import CASES, DRAWS, FLOOR, KEYS, PARCELS, SEED, Anatomy, pinned, primary_pools, require, sha256, t_interval  # noqa: E402

_spec = importlib.util.spec_from_file_location('part_c', EXT / 'scripts/02_alpha05_coverage_sensitivity.py')
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)          # main() is guarded; only functions are used

OUT = HERE / 'outputs'
SPEC_SHA = '54430a15e9fb0199c4a12aeb2a1b1ea5c767fa85d218af28c2b7e4b6cc652916'
AMEND_SHA = '63d9eb5bb1d008b4602f900a60011fe22f862cd88e3ffe8bed36e806444ce0e5'
CONDITIONS = ['original', 'scilpy', 'dipy_cci1', 'dipy_matched']


def analyse(anatomy, pools, m):
    chosen = C.resample(pools, m)
    cov = C.measure(anatomy, pools, chosen)
    Cmean, delta, mc_se, by_batch = C.participant_summary(cov)
    return {'coverage': Cmean, 'delta': delta, 'mc_se': mc_se, 'by_batch': by_batch, 'chosen': chosen, 'cov': cov}


def main():
    require(Path(sys.executable).parent == R / 'scilpy_2026-11-27/software/env/bin', 'Use the pinned scilpy environment')
    require(sha256(HERE / 'SPEC.md') == SPEC_SHA and sha256(HERE / 'SPEC_AMENDMENT_1.md') == AMEND_SHA, 'Specification changed')
    require(not (OUT / 'coverage_comparison_summary.json').exists(), 'Refusing to overwrite step 2 outputs')
    step1 = json.loads(pinned(OUT / 'dipy_filter_summary.json').read_text())
    require(step1['status'] == 'COMPLETE_DIPY_CCI_FILTER' and step1['all_independent_partitions_identical'], 'Step 1 incomplete')
    with pinned(EXT / 'outputs/alpha05_sensitivity_by_participant.csv').open() as f:
        saved = {r['subject']: r for r in csv.DictReader(f)}

    rows, draw_rows, sampled, participants = [], [], {}, {}
    for subject, (session, _) in CASES.items():
        anatomy = Anatomy(subject)
        original = primary_pools(subject, anatomy)
        pools = {c: {} for c in CONDITIONS}
        pools['original'] = original
        for (repeat, source), pool in original.items():
            ids = pool['streamline_id']
            z = np.load(pinned(OUT / 'pools' / f'{subject}__{source}__repeat{repeat}.npz'), allow_pickle=False)
            require(np.array_equal(z['run_local_id'], ids), 'Step 1 IDs differ from the primary pool')
            scil = np.isin(ids, X.alpha05_ids(subject, source, repeat, ids))
            require(np.array_equal(scil, z['keep_scilpy']) and z['keep_d2'].sum() == scil.sum(), 'Step 1 scilpy partition mismatch')
            require(np.array_equal(z['keep_d1'], z['cci_dipy'] >= 1.0), 'D1 partition is not CCI >= 1')
            for cond, keep in [('scilpy', scil), ('dipy_cci1', z['keep_d1']), ('dipy_matched', z['keep_d2'])]:
                pools[cond][repeat, source] = {k: v[keep] for k, v in pool.items()}
        counts = {c: {f'batch{r}_{s}': int(len(pools[c][r, s]['streamline_id'])) for (r, s) in KEYS} for c in CONDITIONS}
        m_star = min(min(counts[c].values()) for c in ['original', 'scilpy', 'dipy_matched'])
        m_four = min(min(counts[c].values()) for c in CONDITIONS)
        require(m_star == int(saved[subject]['common_count_m_star']), 'm* differs from the saved scilpy sensitivity analysis')

        entry = {'session': session, 'pool_counts': counts, 'm_star_three_condition': m_star, 'm_four_condition': m_four}
        done = {}

        def record(analysis, cond, m, res):
            for key in KEYS:
                r, s = key
                sampled[f'{analysis}__{cond}__{subject}__{s}__batch{r}'] = np.array(
                    [pools[cond][key]['streamline_id'][x] for x in res['chosen'][key]], dtype=np.int64)
                for d in range(DRAWS):
                    draw_rows.append({'analysis': analysis, 'subject': subject, 'condition': cond, 'batch': r, 'source': s,
                                      'draw': d, 'matched_paths': m,
                                      **{reg + '_coverage_fraction': res['cov'][key][reg][d] for reg in C.REGIONS}})
            row = {'analysis': analysis, 'subject': subject, 'session': session, 'condition': cond, 'matched_paths': m,
                   'Delta_pp': 100 * res['delta'], 'Delta_mc_se_pp': 100 * res['mc_se'],
                   'Delta_batch1_pp': 100 * res['by_batch'][1], 'Delta_batch2_pp': 100 * res['by_batch'][2]}
            for s in ['PP', 'PT']:
                for reg in ['MFG', 'IFG'] + PARCELS:
                    row[f'{s}_{reg}_coverage_pct'] = 100 * res['coverage'][s][reg]
            rows.append(row)

        # three-condition comparison at m* (added by Amendment 1); also the reproduction gate
        for cond in ['original', 'scilpy', 'dipy_matched']:
            done[cond, m_star] = analyse(anatomy, pools[cond], m_star)
            record('three_condition_at_m_star', cond, m_star, done[cond, m_star])
        for cond, col in [('original', 'Delta_original_pp'), ('scilpy', 'Delta_filtered_pp')]:
            diff = abs(100 * done[cond, m_star]['delta'] - float(saved[subject][col]))
            require(diff < 1e-9, f'{subject}: {cond} contrast at m* does not reproduce the saved value ({diff:.2e})')

        # four-condition comparison at m (SPEC section 4)
        if m_four < FLOOR:
            entry['four_condition_status'] = 'non_estimable'
            entry['four_condition_reason'] = f'A pool has {m_four} paths after CCI >= 1 (fewer than {FLOOR}); not zero coverage.'
        else:
            entry['four_condition_status'] = 'estimable'
            for cond in CONDITIONS:
                if (cond, m_four) not in done:
                    done[cond, m_four] = analyse(anatomy, pools[cond], m_four)
                record('four_condition_at_m', cond, m_four, done[cond, m_four])
        participants[subject] = entry
        line = '  '.join(f"{c}@{m} {100 * r['delta']:+.2f}" for (c, m), r in done.items())
        print(f'{subject}: m*={m_star} m4={m_four}  {line}', flush=True)

    def table(analysis, conds):
        sub = {(r['subject'], r['condition']): r for r in rows if r['analysis'] == analysis}
        subjects = [s for s in CASES if (s, conds[0]) in sub]
        out = {'participants': subjects, 'n': len(subjects)}
        if len(subjects) < 2:
            return out
        d = {c: np.array([sub[s, c]['Delta_pp'] for s in subjects]) for c in conds}
        out['Delta'] = {c: {**t_interval(d[c]), 'values': d[c].tolist(), 'n_negative': int((d[c] < 0).sum())} for c in conds}
        out['change_vs_original'] = {c: {**t_interval(d[c] - d['original']), 'values': (d[c] - d['original']).tolist(),
                                         'n_negative': int((d[c] - d['original'] < 0).sum())} for c in conds if c != 'original'}
        out['difference_vs_scilpy'] = {c: {**t_interval(d[c] - d['scilpy']), 'values': (d[c] - d['scilpy']).tolist()}
                                       for c in conds if c.startswith('dipy')}
        for reg in ['MFG', 'caudalmiddlefrontal']:
            out[f'PT_{reg}_coverage_pct'] = {c: [sub[s, c][f'PT_{reg}_coverage_pct'] for s in subjects] for c in conds}
        return out

    summary = {'status': 'COMPLETE_FILTER_TOOLBOX_COVERAGE_COMPARISON', 'created_utc': datetime.now(timezone.utc).isoformat(),
               'spec_sha256': SPEC_SHA, 'amendment_sha256': AMEND_SHA, 'draws': DRAWS, 'seed': SEED,
               'conditions': {'original': 'anatomical QC only', 'scilpy': 'scilpy 2.3.0 alpha = 0.5',
                              'dipy_cci1': 'DIPY 1.12.1 cluster confidence, defaults, keep CCI >= 1 (D1)',
                              'dipy_matched': 'DIPY CCI, top-k per pool with k = scilpy retained count (D2)'},
               'gate': 'original and scilpy contrasts at m* reproduce alpha05_sensitivity_by_participant.csv (< 1e-9 pp)',
               'four_condition_at_m': table('four_condition_at_m', CONDITIONS),
               'three_condition_at_m_star': table('three_condition_at_m_star', ['original', 'scilpy', 'dipy_matched']),
               'participants': participants,
               'code_sha256': {str(p): sha256(p) for p in [EXT / 'scripts/ext_common.py',
                                                           EXT / 'scripts/02_alpha05_coverage_sensitivity.py', Path(__file__).resolve()]},
               'interval_note': 'Exploratory t-based 95% intervals, participants as units (df = n-1); no p-values.',
               'scope': 'Post hoc sensitivity analysis; published primary estimate unchanged. Agreement between two '
                        'geometric filters does not validate individual paths.'}

    def write_csv(name, data):
        with (OUT / name).open('x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    write_csv('coverage_by_participant_condition.csv', rows)
    write_csv('coverage_per_draw.csv', draw_rows)
    np.savez_compressed(OUT / 'sampled_run_local_ids.npz', **sampled)
    for path, digest in X.LINEAGE.items():
        require(sha256(path) == digest, f'Input changed during run: {path}')
    (OUT / 'input_lineage_step2.json').write_text(json.dumps({'sha256': dict(sorted(X.LINEAGE.items()))}, indent=1) + '\n')
    (OUT / 'coverage_comparison_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    for name in ['four_condition_at_m', 'three_condition_at_m_star']:
        t = summary[name]
        print(name, 'n =', t['n'])
        for c, v in t.get('Delta', {}).items():
            print(f"  {c:13s} " + ' '.join(f'{x:+7.2f}' for x in v['values']) + f"  mean {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]")


if __name__ == '__main__':
    main()
