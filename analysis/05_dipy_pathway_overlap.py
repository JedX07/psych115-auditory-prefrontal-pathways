#!/usr/bin/env python3
"""Step 3: pathway-level comparison of the filters (SPEC_AMENDMENT_2.md, parts A-C).

A. exact full-parent .tck exports of the DIPY-kept / rejected paths (outside the run folders)
B. frontal endpoint composition per pool and condition (descriptive counts)
C. spatial overlap of the kept pathways, with chance and repeat yardsticks
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
import nibabel as nib
import numpy as np
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parents[1]
R = HERE.parent
EXT = R / 'coverage_extension_2026-12-09'
sys.path.insert(0, str(EXT / 'scripts'))
import ext_common as X  # noqa: E402
from ext_common import CASES, PARCELS, Anatomy, pinned, primary_pools, require, run_dir, sha256  # noqa: E402

HELPER = R / 'scripts/run_s003_pathway_pilot.py'
HELPER_SHA = '60732fd515959acd66da845d9df6f116b3bb57bf6d666253c112e96b263986a2'   # as pinned by Codex's alpha 0.5 driver
require(sha256(HELPER) == HELPER_SHA, 'Codex TCK helper changed')
sys.path.insert(0, str(R / 'scripts'))
from run_s003_pathway_pilot import read_tck_endpoints, write_selected_tck  # noqa: E402

OUT = HERE / 'outputs'
AMEND2_SHA = '12d76f6b755ccb9d8ec87b4e84affc8ef902decea56658b20a9233aa061ad59d'
STEP_MM, VOXEL_MM, DRAWS, SEED = 0.2, 1.0, 200, 115
CONDS = {'scilpy': 'keep_scilpy', 'dipy_cci1': 'keep_d1', 'dipy_matched': 'keep_d2'}


def voxel_keys(track):
    """Voxels (1-mm scanner-frame grid) crossed by one path, densified to <= 0.2 mm steps."""
    s = np.asarray(track, dtype=np.float64)
    seg = np.linalg.norm(np.diff(s, axis=0), axis=1)
    parts = [s[:1]]
    for a, b, length in zip(s[:-1], s[1:], seg):
        n = max(1, int(np.ceil(length / STEP_MM)))
        t = (np.arange(1, n + 1) / n)[:, None]
        parts.append(a + t * (b - a))
    v = np.floor(np.vstack(parts) / VOXEL_MM).astype(np.int64) + 2000
    require(v.min() >= 0 and v.max() < 4000, 'Coordinate outside the voxel key range')
    return np.unique(v[:, 0] * 16_000_000 + v[:, 1] * 4000 + v[:, 2])


def dice(a, b):
    total = int(a.sum()) + int(b.sum())
    return None if total == 0 else 2.0 * int((a & b).sum()) / total


def overlap(M, occ_all, keep_a, keep_b):
    """Overlap measures between two subsets of one pool. M: paths x voxels (0/1)."""
    if keep_a.sum() == 0 or keep_b.sum() == 0:
        return {'dice': None, 'density_r': None, 'pruned_dice': None}
    da = np.asarray(M[keep_a].sum(axis=0)).ravel()
    db = np.asarray(M[keep_b].sum(axis=0)).ravel()
    oa, ob = da > 0, db > 0
    u = oa | ob
    r = None
    if u.sum() > 2 and da[u].std() > 0 and db[u].std() > 0:
        r = float(np.corrcoef(da[u], db[u])[0, 1])
    return {'dice': dice(oa, ob), 'density_r': r, 'pruned_dice': dice(occ_all & ~oa, occ_all & ~ob)}


def main():
    require(Path(sys.executable).parent == R / 'scilpy_2026-11-27/software/env/bin', 'Use the pinned scilpy environment')
    require(sha256(HERE / 'SPEC_AMENDMENT_2.md') == AMEND2_SHA, 'Amendment 2 changed')
    require(not (OUT / 'pathway_summary.json').exists() and not (OUT / 'tck').exists(), 'Refusing to overwrite step 3 outputs')
    step1 = json.loads(pinned(OUT / 'dipy_filter_summary.json').read_text())
    require(step1['status'] == 'COMPLETE_DIPY_CCI_FILTER', 'Step 1 incomplete')
    (OUT / 'tck').mkdir()

    pool_rows, comp_rows, exports, occupied = [], [], {}, {}
    for subject, (session, _) in CASES.items():
        anatomy = Anatomy(subject)
        pools = primary_pools(subject, anatomy)
        for source in ['PP', 'PT']:
            for repeat in [1, 2]:
                name = f'{subject}__{source}__repeat{repeat}'
                rd = run_dir(subject, source, repeat)
                qc = json.loads(pinned(rd / 'qc/summary.json').read_text())
                z = np.load(pinned(OUT / 'pools' / f'{name}.npz'), allow_pickle=False)
                ids = z['run_local_id']
                pool = pools[repeat, source]
                require(np.array_equal(ids, pool['streamline_id']), f'{name}: pool IDs differ')
                tck = pinned(rd / 'qc/retained_full_parents.tck', qc['output_sha256'][str(rd / 'qc/retained_full_parents.tck')])
                tracks = [np.array(t) for t in nib.streamlines.load(str(tck), lazy_load=False).streamlines]
                require(len(tracks) == len(ids), f'{name}: path count mismatch')
                raw = pinned(rd / 'tracks.tck', qc['input_sha256'].get(str(rd / 'tracks.tck')))
                _, starts, stops, data, _ = read_tck_endpoints(raw)
                require(all(np.array_equal(t, data[starts[i]:stops[i]]) for t, i in zip(tracks, ids)),
                        f'{name}: QC paths differ from the original tracking output')
                keep = {c: z[k].astype(bool) for c, k in CONDS.items()}
                keep['original'] = np.ones(len(ids), bool)

                # A. exact exports for the two DIPY conditions
                d = OUT / 'tck' / name
                d.mkdir()
                for cond in ['dipy_cci1', 'dipy_matched']:
                    for label, mask in [('retained', keep[cond]), ('rejected', ~keep[cond])]:
                        sel = ids[mask]
                        np.save(d / f'{cond}_{label}_ids.npy', sel)
                        rec = {'count': int(len(sel)), 'written': False}
                        if len(sel):
                            p = d / f'{cond}_{label}_full_parents.tck'
                            write_selected_tck(p, data, starts, stops, sel)
                            back = nib.streamlines.load(str(p), lazy_load=False).streamlines
                            want = [t for t, m in zip(tracks, mask) if m]
                            require(len(back) == len(want) and all(np.array_equal(a, b) for a, b in zip(back, want)),
                                    f'{name}: exported {cond} {label} paths differ from the originals')
                            rec.update(written=True, path=str(p), sha256=sha256(p), exact_reload=True)
                        exports[f'{name}__{cond}__{label}'] = rec

                # B. endpoint composition (descriptive counts)
                parcel_at = np.array([next(p for p in PARCELS if anatomy.parcel[p][v]) for v in pool['target_vertex']])
                for cond, mask in keep.items():
                    row = {'subject': subject, 'session': session, 'source': source, 'repeat': repeat, 'condition': cond,
                           'primary_count': int(len(ids)), 'retained_count': int(mask.sum()),
                           **{p: int(np.sum(parcel_at[mask] == p)) for p in PARCELS}}
                    row['MFG'] = row[PARCELS[0]] + row[PARCELS[1]]
                    row['IFG'] = sum(row[p] for p in PARCELS[2:])
                    require(row['MFG'] + row['IFG'] == row['retained_count'], f'{name}: endpoint outside the five parcels')
                    comp_rows.append(row)

                # C. spatial overlap
                keys = [voxel_keys(t) for t in tracks]
                allkeys, inv = np.unique(np.concatenate(keys), return_inverse=True)
                rows_i = np.repeat(np.arange(len(keys)), [len(k) for k in keys])
                M = csr_matrix((np.ones(len(inv), np.int32), (rows_i, inv)), shape=(len(keys), len(allkeys)))
                occ_all = np.ones(len(allkeys), bool)
                for cond, mask in keep.items():
                    occupied[name, cond] = set(allkeys[np.asarray(M[mask].sum(axis=0)).ravel() > 0].tolist()) if mask.any() else set()
                rng = np.random.default_rng(SEED)
                row = {'subject': subject, 'source': source, 'repeat': repeat, 'input_count': int(len(ids)),
                       'unfiltered_volume_mm3': int(len(allkeys)), 'scilpy_retained': int(keep['scilpy'].sum()),
                       'scilpy_volume_fraction': len(occupied[name, 'scilpy']) / len(allkeys)}
                for cond in ['dipy_cci1', 'dipy_matched']:
                    k = int(keep[cond].sum())
                    row[f'{cond}_retained'] = k
                    row[f'{cond}_volume_fraction'] = len(occupied[name, cond]) / len(allkeys)
                    obs = overlap(M, occ_all, keep['scilpy'], keep[cond])
                    for key, val in obs.items():
                        row[f'{cond}_{key}'] = val
                    if k == 0:
                        for key in obs:
                            row[f'{cond}_{key}_chance_mean'] = row[f'{cond}_{key}_chance_lo'] = row[f'{cond}_{key}_chance_hi'] = None
                        continue
                    sims = {key: [] for key in obs}
                    for _ in range(DRAWS):
                        rand = np.zeros(len(ids), bool)
                        rand[rng.choice(len(ids), k, replace=False)] = True
                        for key, val in overlap(M, occ_all, keep['scilpy'], rand).items():
                            if val is not None:
                                sims[key].append(val)
                    for key, vals in sims.items():
                        row[f'{cond}_{key}_chance_mean'] = float(np.mean(vals)) if vals else None
                        row[f'{cond}_{key}_chance_lo'] = float(np.percentile(vals, 2.5)) if vals else None
                        row[f'{cond}_{key}_chance_hi'] = float(np.percentile(vals, 97.5)) if vals else None
                pool_rows.append(row)
                print(f"{name}: vol {len(allkeys)}  Dice scilpy~D1 {row['dipy_cci1_dice']}  scilpy~D2 "
                      f"{row['dipy_matched_dice']:.3f} (chance {row['dipy_matched_dice_chance_mean']:.3f})  pruned D2 "
                      f"{row['dipy_matched_pruned_dice']} (chance {row['dipy_matched_pruned_dice_chance_mean']})", flush=True)

    # repeat yardstick: batch 1 vs batch 2 of the same participant and source, per condition
    repeat_rows = []
    for subject in CASES:
        for source in ['PP', 'PT']:
            row = {'subject': subject, 'source': source}
            for cond in ['original', 'scilpy', 'dipy_cci1', 'dipy_matched']:
                a, b = occupied[f'{subject}__{source}__repeat1', cond], occupied[f'{subject}__{source}__repeat2', cond]
                row[f'{cond}_repeat_dice'] = (2 * len(a & b) / (len(a) + len(b))) if a and b else None
            repeat_rows.append(row)

    def mean(values):
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if values else None
    part_rows = []
    numeric = [k for k in pool_rows[0] if k not in ('subject', 'source', 'repeat')]
    for subject in CASES:
        mine = [r for r in pool_rows if r['subject'] == subject]
        row = {'subject': subject, 'pools': len(mine),
               'pools_with_no_D1_paths': sum(r['dipy_cci1_retained'] == 0 for r in mine)}
        row.update({k: mean([r[k] for r in mine]) for k in numeric if k.endswith(('dice', 'density_r', 'chance_mean', 'fraction'))})
        for cond in ['original', 'scilpy', 'dipy_cci1', 'dipy_matched']:
            row[f'{cond}_repeat_dice'] = mean([r[f'{cond}_repeat_dice'] for r in repeat_rows if r['subject'] == subject])
        part_rows.append(row)

    def write_csv(name, data):
        with (OUT / name).open('x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    write_csv('pathway_overlap_by_pool.csv', pool_rows)
    write_csv('pathway_overlap_by_participant.csv', part_rows)
    write_csv('pathway_repeat_dice.csv', repeat_rows)
    write_csv('endpoint_composition_all_conditions.csv', comp_rows)
    for path, digest in X.LINEAGE.items():
        require(sha256(path) == digest, f'Input changed during run: {path}')
    (OUT / 'input_lineage_step3.json').write_text(json.dumps({'sha256': dict(sorted(X.LINEAGE.items()))}, indent=1) + '\n')
    (OUT / 'pathway_summary.json').write_text(json.dumps({
        'status': 'COMPLETE_PATHWAY_EXPORTS_AND_OVERLAP', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'amendment_sha256': AMEND2_SHA, 'voxel_mm': VOXEL_MM, 'densify_step_mm': STEP_MM, 'chance_draws': DRAWS, 'seed': SEED,
        'exports': exports, 'exports_written': sum(e['written'] for e in exports.values()),
        'empty_sets_not_written': [k for k, e in exports.items() if not e['written']],
        'by_participant': part_rows, 'code_sha256': {str(p): sha256(p) for p in [HELPER, EXT / 'scripts/ext_common.py', Path(__file__).resolve()]},
        'scope': 'Descriptive spatial agreement between filters; not anatomical validation of any path.'}, indent=1) + '\n')
    print(json.dumps({'exports_written': sum(e['written'] for e in exports.values()), 'pools': len(pool_rows)}))


if __name__ == '__main__':
    main()
