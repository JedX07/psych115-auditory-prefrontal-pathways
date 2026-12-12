#!/usr/bin/env python3
"""Part A (baseline reproduction gate) and Part B (five-parcel coverage).

Re-measures the exact saved primary subsamples with the independent code in
ext_common.py. Part B outputs are written only if Part A reproduces every frozen
per-draw value. See SPEC.md. Exploratory; the published primary is not replaced.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone

sys.dont_write_bytecode = True
import numpy as np

from ext_common import (CASES, DRAWS, IFG, KEYS, MFG, OUT, PARCELS, PUBLISHED_DELTA_PP, PUBLISHED_M, R,
                        Anatomy, pinned, primary_pools, require, sha256, t_interval, write_lineage)

TOL_GATE = 1e-9
REGIONS = PARCELS + ['MFG', 'IFG']


def frozen_cross_check(anatomy, vertices, rng):
    """Compare neighbourhoods with the frozen Footprints class on sampled anchors."""
    sys.path.insert(0, str(R / 'scripts'))
    sys.path.insert(0, str(R / 'anatomical_qc_2026-11-28/scripts'))
    from summarize_endpoint_comparison import Footprints          # frozen, read-only
    from summarize_s003_pathway_pilot import graph_from_mesh
    from surface_metrics import vertex_areas_mm2
    frozen_area = vertex_areas_mm2(anatomy.vertices, anatomy.faces)
    require(np.allclose(frozen_area, anatomy.area, rtol=0, atol=1e-12), 'Vertex areas differ from frozen code')
    fp = Footprints(graph_from_mesh(anatomy.vertices, anatomy.faces), frozen_area, anatomy.mfg, anatomy.ifg,
                    anatomy.parcel)
    sample = rng.choice(vertices, min(150, len(vertices)), replace=False)
    for v in sample:
        mine = np.zeros(len(anatomy.area), bool)
        mine[anatomy.neighbourhood(v)] = True
        theirs = np.zeros(len(anatomy.area), bool)
        theirs[fp.domain_ids[fp.footprint(np.array([v]), 2.0)]] = True
        require(np.array_equal(mine, theirs), f'Neighbourhood differs from frozen code at vertex {v}')
    return len(sample)


def main():
    OUT.mkdir(exist_ok=True)
    require(not (OUT / 'baseline_reproduction.json').exists(), 'Refusing to overwrite existing Part A/B outputs')
    draw_rows, part_rows, decomp_rows, baseline = [], [], [], {'participants': {}}
    deltas = {}
    check_rng = np.random.default_rng(20261209)
    for subject, (session, branch) in CASES.items():
        anatomy = Anatomy(subject)
        pools = primary_pools(subject, anatomy)
        counts = {f'repeat{r}_{s}': len(p['streamline_id']) for (r, s), p in pools.items()}
        m = min(counts.values())
        require(m == PUBLISHED_M[subject], 'Matched count differs from the paper')

        saved = np.load(pinned(branch / 'comparison_primary/sampled_run_local_ids.npz'), allow_pickle=False)
        with pinned(branch / 'comparison_primary/matched_subsampling_draws.csv').open() as f:
            frozen = [row for row in csv.DictReader(f) if row['subject'] == subject and row['phase'] == 'anatomical_qc']
        require(len(frozen) == DRAWS and [int(r['draw']) for r in frozen] == list(range(DRAWS)), 'Frozen draw table incomplete')

        all_targets = np.unique(np.concatenate([p['target_vertex'] for p in pools.values()]))
        n_checked = frozen_cross_check(anatomy, all_targets, check_rng)

        cov = {key: {reg: np.empty(DRAWS) for reg in REGIONS} for key in KEYS}
        for (repeat, source) in KEYS:
            pool = pools[repeat, source]
            ids = saved[f'anatomical_qc__{subject}__{source}__repeat{repeat}']
            require(ids.shape == (DRAWS, m), 'Saved subsample shape mismatch')
            for d in range(DRAWS):
                require(len(np.unique(ids[d])) == m, 'Saved draw repeats a path')
                rows = np.searchsorted(pool['streamline_id'], ids[d])
                require(np.all(rows < len(pool['streamline_id']))
                        and np.array_equal(pool['streamline_id'][rows], ids[d]), 'Saved ID absent from its own run pool')
                c = anatomy.coverage(anatomy.footprint(pool['target_vertex'][rows]))
                for reg in REGIONS:
                    cov[repeat, source][reg][d] = c[reg]
                draw_rows.append({'subject': subject, 'session': session, 'batch': repeat, 'source': source, 'draw': d,
                                  'matched_paths': m, **{reg + '_coverage_fraction': c[reg] for reg in REGIONS}})

        # ---- Part A gate: reproduce every frozen per-draw value -------------------
        worst = 0.0
        for repeat in [1, 2]:
            for source in ['PP', 'PT']:
                for mine, theirs in [('MFG', 'dorsal'), ('IFG', 'ventral')]:
                    old = np.array([float(r[f'repeat{repeat}_{source}_{theirs}']) for r in frozen])
                    worst = max(worst, float(np.abs(cov[repeat, source][mine] - old).max()))
            new_c = ((cov[repeat, 'PT']['MFG'] - cov[repeat, 'PT']['IFG'])
                     - (cov[repeat, 'PP']['MFG'] - cov[repeat, 'PP']['IFG']))
            old_c = np.array([float(r[f'repeat{repeat}_PT_minus_PP_dorsal_ventral_contrast']) for r in frozen])
            worst = max(worst, float(np.abs(new_c - old_c).max()))
        require(worst <= TOL_GATE, f'{subject}: frozen per-draw values not reproduced (max abs diff {worst})')

        # ---- Part B gate: area-weighted regrouping ------------------------------
        w = anatomy.contrast_weights()
        regroup = 0.0
        for key in KEYS:
            mfg = sum(cov[key][p] * anatomy.region_area[p] for p in MFG) / anatomy.region_area['MFG']
            ifg = sum(cov[key][p] * anatomy.region_area[p] for p in IFG) / anatomy.region_area['IFG']
            regroup = max(regroup, float(np.abs(mfg - cov[key]['MFG']).max()), float(np.abs(ifg - cov[key]['IFG']).max()))
        require(regroup <= 1e-12, f'{subject}: area-weighted regrouping does not reproduce MFG/IFG ({regroup})')

        # participant-level values: mean over draws, then equal mean over batches
        C = {s: {reg: float(np.mean([cov[1, s][reg].mean(), cov[2, s][reg].mean()])) for reg in REGIONS}
             for s in ['PP', 'PT']}
        delta = (C['PT']['MFG'] - C['PT']['IFG']) - (C['PP']['MFG'] - C['PP']['IFG'])
        contributions = {p: w[p] * (C['PT'][p] - C['PP'][p]) for p in PARCELS}
        require(abs(sum(contributions.values()) - delta) <= 1e-12, 'Parcel contributions do not sum to Delta')
        require(abs(100 * delta - PUBLISHED_DELTA_PP[subject]) <= 1e-9, f'{subject}: published Delta not reproduced')
        deltas[subject] = 100 * delta

        for s in ['PP', 'PT']:
            for reg in REGIONS:
                per_batch = [cov[r, s][reg] for r in [1, 2]]
                mc_se = float(np.sqrt(sum(x.var(ddof=1) / DRAWS for x in per_batch)) / 2)
                part_rows.append({'subject': subject, 'session': session, 'source': s, 'region': reg,
                                  'matched_paths': m, 'region_area_mm2': anatomy.region_area[reg],
                                  'coverage_pct': 100 * C[s][reg],
                                  'coverage_pct_batch1': 100 * per_batch[0].mean(),
                                  'coverage_pct_batch2': 100 * per_batch[1].mean(),
                                  'monte_carlo_se_pct': 100 * mc_se})
        for p in PARCELS:
            decomp_rows.append({'subject': subject, 'session': session, 'parcel': p,
                                'group': 'MFG' if p in MFG else 'IFG', 'parcel_area_mm2': anatomy.region_area[p],
                                'weight': w[p], 'PP_coverage_pct': 100 * C['PP'][p], 'PT_coverage_pct': 100 * C['PT'][p],
                                'PT_minus_PP_coverage_pp': 100 * (C['PT'][p] - C['PP'][p]),
                                'contribution_to_Delta_pp': 100 * contributions[p], 'Delta_pp': 100 * delta})
        baseline['participants'][subject] = {
            'session': session, 'pool_counts': counts, 'matched_paths': m,
            'max_abs_diff_vs_frozen_per_draw_fraction': worst, 'max_abs_regrouping_error_fraction': regroup,
            'frozen_neighbourhoods_cross_checked': n_checked,
            'Delta_pp': 100 * delta, 'published_Delta_pp': PUBLISHED_DELTA_PP[subject],
            'coverage_pct': {s: {reg: 100 * C[s][reg] for reg in ['MFG', 'IFG']} for s in ['PP', 'PT']},
            'IFG_exceeds_MFG': {s: bool(C[s]['IFG'] > C[s]['MFG']) for s in ['PP', 'PT']},
            'mesh_vertices': int(len(anatomy.area)), 'region_area_mm2': anatomy.region_area}
        print(f'{subject}: m={m}  Delta={100 * delta:+.4f} pp  max diff vs frozen {worst:.2e}  regroup {regroup:.2e}', flush=True)

    summary = t_interval([deltas[s] for s in CASES])
    require(abs(summary['mean'] - (-6.014771766017219)) < 1e-9 and abs(summary['lo'] - (-9.99248887767358)) < 1e-8
            and abs(summary['hi'] - (-2.0370546543608574)) < 1e-8, 'Published mean / interval not reproduced')
    baseline.update({'status': 'PASS_BASELINE_REPRODUCED', 'created_utc': datetime.now(timezone.utc).isoformat(),
                     'group': summary, 'gate_tolerance_fraction': TOL_GATE,
                     'all_participants_negative': all(v < 0 for v in deltas.values()),
                     'script_sha256': sha256(__file__),
                     'implementation': 'independent vertex areas and SciPy bounded Dijkstra; frozen class used as cross-check only'})

    def write_csv(name, rows):
        with (OUT / name).open('x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    write_csv('per_draw_coverage_primary_subsamples.csv', draw_rows)
    write_csv('five_parcel_coverage_by_participant.csv', part_rows)
    write_csv('primary_contrast_parcel_decomposition.csv', decomp_rows)
    write_lineage('input_lineage_parts_A_B.json')
    (OUT / 'baseline_reproduction.json').write_text(json.dumps(baseline, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
