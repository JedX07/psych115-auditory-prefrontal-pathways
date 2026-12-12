#!/usr/bin/env python3
"""Part C: the primary coverage contrast before and after scilpy alpha = 0.5.

Both conditions are resampled at one common count per participant (minimum over
the eight original/filtered x PP/PT x batch pools). Sensitivity analysis only;
the published primary estimate is neither recomputed differently nor replaced.
Requires Part A to have passed. See SPEC.md.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone

sys.dont_write_bytecode = True
import numpy as np

from ext_common import (CASES, DRAWS, FLOOR, IFG, KEYS, MFG, OUT, PARCELS, PUBLISHED_DELTA_PP, PUBLISHED_M, R, SEED,
                        Anatomy, alpha05_ids, pinned, primary_pools, require, sha256, t_interval, write_lineage)

REGIONS = PARCELS + ['MFG', 'IFG']


def resample(pools, m, seed=SEED):
    """Frozen sampling rule: one generator, batch1 PP, batch1 PT, batch2 PP, batch2 PT per draw."""
    rng = np.random.default_rng(seed)
    chosen = {key: [] for key in KEYS}
    for _ in range(DRAWS):
        for key in KEYS:
            rows = np.arange(len(pools[key]['streamline_id']))
            if len(rows) != m:
                rows = rng.choice(rows, m, replace=False)
            chosen[key].append(rows)
    return chosen


def measure(anatomy, pools, chosen):
    cov = {key: {reg: np.empty(DRAWS) for reg in REGIONS} for key in KEYS}
    for key in KEYS:
        for d, rows in enumerate(chosen[key]):
            c = anatomy.coverage(anatomy.footprint(pools[key]['target_vertex'][rows]))
            for reg in REGIONS:
                cov[key][reg][d] = c[reg]
    return cov


def participant_summary(cov):
    C = {s: {reg: float(np.mean([cov[1, s][reg].mean(), cov[2, s][reg].mean()])) for reg in REGIONS}
         for s in ['PP', 'PT']}
    per_draw = {r: (cov[r, 'PT']['MFG'] - cov[r, 'PT']['IFG']) - (cov[r, 'PP']['MFG'] - cov[r, 'PP']['IFG'])
                for r in [1, 2]}
    delta = float(np.mean([per_draw[1].mean(), per_draw[2].mean()]))
    mc_se = float(np.sqrt(per_draw[1].var(ddof=1) / DRAWS + per_draw[2].var(ddof=1) / DRAWS) / 2)
    return C, delta, mc_se, {r: float(per_draw[r].mean()) for r in [1, 2]}


def main():
    gate = json.loads((OUT / 'baseline_reproduction.json').read_text())
    require(gate['status'] == 'PASS_BASELINE_REPRODUCED', 'Part A gate has not passed')
    require(not (OUT / 'alpha05_sensitivity_summary.json').exists(), 'Refusing to overwrite Part C outputs')

    with pinned(R / 'scilpy_alpha_0p5_all_five_2026-11-30/alpha0p5_counts_all_runs.csv').open() as f:
        saved_counts = {(r['subject'], r['source'], int(r['repeat'])): (int(r['primary_count']), int(r['alpha0p5_retained']))
                        for r in csv.DictReader(f)}
    require(len(saved_counts) == 20, 'Expected 20 alpha 0.5 run records')

    part_rows, draw_rows, parcel_rows, sampled_all, result = [], [], [], {}, {'participants': {}}
    total_before = total_after = 0
    for subject, (session, branch) in CASES.items():
        anatomy = Anatomy(subject)
        original = primary_pools(subject, anatomy)
        filtered = {}
        for (repeat, source), pool in original.items():
            ids = alpha05_ids(subject, source, repeat, pool['streamline_id'])
            keep = np.isin(pool['streamline_id'], ids)
            require(keep.sum() == len(ids), 'alpha 0.5 ID outside its own run pool')
            filtered[repeat, source] = {k: v[keep] for k, v in pool.items()}
            require(saved_counts[subject, source, repeat] == (len(pool['streamline_id']), len(ids)),
                    'Counts differ from alpha0p5_counts_all_runs.csv')
            total_before += len(pool['streamline_id'])
            total_after += len(ids)
        conditions = {'original': original, 'filtered': filtered}
        counts = {cond: {f'batch{r}_{s}': len(p[r, s]['streamline_id']) for (r, s) in KEYS} for cond, p in conditions.items()}
        m_star = min(min(c.values()) for c in counts.values())

        # resampler check: at the published count it must regenerate the saved primary draws
        saved = np.load(pinned(branch / 'comparison_primary/sampled_run_local_ids.npz'), allow_pickle=False)
        replay = resample(original, PUBLISHED_M[subject])
        for (repeat, source) in KEYS:
            mine = np.array([original[repeat, source]['streamline_id'][rows] for rows in replay[repeat, source]])
            require(np.array_equal(mine, saved[f'anatomical_qc__{subject}__{source}__repeat{repeat}']),
                    f'{subject}: resampler does not regenerate the saved primary draws')

        entry = {'session': session, 'pool_counts': counts, 'common_count_m_star': m_star,
                 'published_primary_count': PUBLISHED_M[subject], 'support_floor': FLOOR,
                 'retained_fraction': {k: counts['filtered'][k] / counts['original'][k] for k in counts['original']}}
        if m_star < FLOOR:
            entry.update(status='non_estimable', reason='A pool has fewer than 20 paths; not zero coverage.')
            result['participants'][subject] = entry
            print(f'{subject}: non-estimable (m*={m_star})', flush=True)
            continue

        summaries = {}
        for cond, pools in conditions.items():
            chosen = resample(pools, m_star)
            cov = measure(anatomy, pools, chosen)
            C, delta, mc_se, by_batch = participant_summary(cov)
            summaries[cond] = (C, delta, mc_se, by_batch)
            for key in KEYS:
                r, s = key
                sampled_all[f'{cond}__{subject}__{s}__batch{r}'] = np.array(
                    [pools[key]['streamline_id'][rows] for rows in chosen[key]], dtype=np.int64)
                for d in range(DRAWS):
                    draw_rows.append({'subject': subject, 'condition': cond, 'batch': r, 'source': s, 'draw': d,
                                      'matched_paths': m_star,
                                      **{reg + '_coverage_fraction': cov[key][reg][d] for reg in REGIONS}})
            for s in ['PP', 'PT']:
                for p in PARCELS:
                    parcel_rows.append({'subject': subject, 'session': session, 'condition': cond, 'source': s,
                                        'parcel': p, 'matched_paths': m_star, 'coverage_pct': 100 * C[s][p]})
        (Co, do, seo, bo), (Cf, df, sef, bf) = summaries['original'], summaries['filtered']
        row = {'subject': subject, 'session': session, 'common_count_m_star': m_star,
               'published_primary_count': PUBLISHED_M[subject],
               'published_primary_Delta_pp': PUBLISHED_DELTA_PP[subject]}
        for label, C in [('original', Co), ('filtered', Cf)]:
            for s in ['PP', 'PT']:
                for g in ['MFG', 'IFG']:
                    row[f'{label}_{s}_{g}_coverage_pct'] = 100 * C[s][g]
        row.update({'Delta_original_pp': 100 * do, 'Delta_original_mc_se_pp': 100 * seo,
                    'Delta_filtered_pp': 100 * df, 'Delta_filtered_mc_se_pp': 100 * sef,
                    'change_filtered_minus_original_pp': 100 * (df - do),
                    'change_mc_se_pp': 100 * float(np.hypot(seo, sef)),
                    'Delta_original_batch1_pp': 100 * bo[1], 'Delta_original_batch2_pp': 100 * bo[2],
                    'Delta_filtered_batch1_pp': 100 * bf[1], 'Delta_filtered_batch2_pp': 100 * bf[2]})
        part_rows.append(row)
        entry.update(status='estimable', **{k: v for k, v in row.items() if k not in ('subject', 'session')})
        result['participants'][subject] = entry
        print(f"{subject}: m*={m_star}  orig {100 * do:+.3f}  filt {100 * df:+.3f}  change {100 * (df - do):+.3f} pp "
              f"(MC SE {100 * np.hypot(seo, sef):.3f})", flush=True)

    require((total_after, total_before) == (5860, 7163), 'Total retained / input counts differ from the paper')
    est = [r for r in part_rows]
    group = {'n_estimable': len(est),
             'Delta_original_at_m_star': t_interval([r['Delta_original_pp'] for r in est]),
             'Delta_filtered_at_m_star': t_interval([r['Delta_filtered_pp'] for r in est]),
             'change_filtered_minus_original': t_interval([r['change_filtered_minus_original_pp'] for r in est]),
             'published_primary': t_interval([r['published_primary_Delta_pp'] for r in est]),
             'n_negative': {'original': sum(r['Delta_original_pp'] < 0 for r in est),
                            'filtered': sum(r['Delta_filtered_pp'] < 0 for r in est)},
             'interval_note': 'Exploratory t-based 95% intervals, participants as units (df = n-1); no p-values.'}
    result.update({'status': 'COMPLETE_ALPHA_0P5_COVERAGE_SENSITIVITY', 'created_utc': datetime.now(timezone.utc).isoformat(),
                   'group': group, 'total_paths_before_filter': total_before, 'total_paths_after_filter': total_after,
                   'draws': DRAWS, 'seed': SEED, 'numpy_version': np.__version__, 'script_sha256': sha256(__file__),
                   'scope': 'Sensitivity analysis; published primary estimate unchanged. Filtering is geometric, '
                            'not validation of individual paths.'})

    def write_csv(name, rows):
        with (OUT / name).open('x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    write_csv('alpha05_sensitivity_by_participant.csv', part_rows)
    write_csv('alpha05_sensitivity_per_draw.csv', draw_rows)
    write_csv('alpha05_sensitivity_five_parcel.csv', parcel_rows)
    np.savez_compressed(OUT / 'alpha05_sensitivity_sampled_run_local_ids.npz', **sampled_all)
    write_lineage('input_lineage_part_C.json')
    (OUT / 'alpha05_sensitivity_summary.json').write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(group, indent=1))


if __name__ == '__main__':
    main()
