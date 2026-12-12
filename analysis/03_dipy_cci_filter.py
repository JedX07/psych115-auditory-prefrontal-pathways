#!/usr/bin/env python3
"""Step 1: DIPY cluster-confidence filter on the 20 anatomical-QC pools.

Inputs are exactly the pools scilpy alpha = 0.5 was run on. Nothing is written
outside this analysis directory. Read SPEC.md first (written before this ran).
"""
from __future__ import annotations

import csv
import inspect
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parents[1]
R = HERE.parent
EXT = R / 'coverage_extension_2026-12-09'
sys.path.insert(0, str(EXT / 'scripts'))
import ext_common as X  # noqa: E402  (hash recorded below)
from ext_common import CASES, pinned, require, run_dir, sha256  # noqa: E402

import dipy  # noqa: E402
from dipy.tracking.streamline import cluster_confidence, length  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

OUT = HERE / 'outputs'
MAX_MDF, SUBSAMPLE, POWER, KEEP_AT = 5, 12, 1, 1.0
SPEC_SHA = '54430a15e9fb0199c4a12aeb2a1b1ea5c767fa85d218af28c2b7e4b6cc652916'


def independent_cci(tracks):
    """Separately written CCI: arc-length resample to 12 points, MDF, sum of 1/d for 0 < d < 5 mm."""
    pts = np.empty((len(tracks), SUBSAMPLE, 3))
    for i, s in enumerate(tracks):
        s = np.asarray(s, dtype=np.float64)
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
        at = np.linspace(0.0, arc[-1], SUBSAMPLE)
        pts[i] = np.column_stack([np.interp(at, arc, s[:, k]) for k in range(3)])
    out = np.empty(len(tracks))
    for i in range(len(tracks)):
        direct = np.linalg.norm(pts - pts[i], axis=2).mean(axis=1)
        flipped = np.linalg.norm(pts - pts[i][::-1], axis=2).mean(axis=1)
        d = np.minimum(direct, flipped)
        d = d[(d > 0) & (d < MAX_MDF)]
        out[i] = np.sum(1.0 / d ** POWER)
    return out


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = float(np.mean(a == b))
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return None if pe == 1 else (po - pe) / (1 - pe)


def main():
    require(Path(sys.executable).parent == R / 'scilpy_2026-11-27/software/env/bin', 'Use the pinned scilpy environment')
    require(sha256(HERE / 'SPEC.md') == SPEC_SHA, 'SPEC.md changed after it was fixed')
    require(not (OUT / 'dipy_filter_summary.json').exists(), 'Refusing to overwrite step 1 outputs')
    require(dipy.__version__ == '1.12.1', 'Unexpected DIPY version')
    defaults = {k: v.default for k, v in inspect.signature(cluster_confidence).parameters.items() if k != 'streamlines'}
    require(defaults == {'max_mdf': MAX_MDF, 'subsample': SUBSAMPLE, 'power': POWER, 'override': False},
            f'DIPY defaults differ from SPEC: {defaults}')
    (OUT / 'pools').mkdir()

    rows, summary_pools = [], {}
    for subject, (session, _) in CASES.items():
        for source in ['PP', 'PT']:
            for repeat in [1, 2]:
                rd = run_dir(subject, source, repeat)
                name = f'{subject}__{source}__repeat{repeat}'
                qc = json.loads(pinned(rd / 'qc/summary.json').read_text())
                require(qc['status'] == 'COMPLETE_ANATOMICAL_GEOMETRIC_QC' and qc['pending_union'] == 0
                        and (qc['subject'], qc['session'], qc['source'], qc['repeat']) == (subject, session, source, repeat),
                        f'{name}: QC record is not the completed primary QC')
                tck = pinned(rd / 'qc/retained_full_parents.tck', qc['output_sha256'][str(rd / 'qc/retained_full_parents.tck')])
                idp = pinned(rd / 'qc/retained_ids.npy', qc['output_sha256'][str(rd / 'qc/retained_ids.npy')])
                ids = np.load(idp, allow_pickle=False)
                loaded = nib.streamlines.load(str(tck), lazy_load=False).tractogram
                require(np.array_equal(loaded.affine_to_rasmm, np.eye(4)), f'{name}: coordinates are not scanner RAS')
                tracks = loaded.streamlines
                require(len(tracks) == len(ids) == qc['captures']['2']['retained'] and np.array_equal(ids, np.sort(ids))
                        and len(np.unique(ids)) == len(ids), f'{name}: ID order/count mismatch')
                before = [np.array(t, copy=True) for t in tracks]

                # scilpy alpha = 0.5 partition and scores for the same pool (validated by ext_common)
                scil_keep_ids = X.alpha05_ids(subject, source, repeat, ids)
                sd = rd / 'scilpy_alpha_0p5'
                summ = json.loads((sd / 'summary.json').read_text())
                with pinned(sd / 'classification.csv', summ['output_sha256'][str(sd / 'classification.csv')]).open() as f:
                    cls = list(csv.DictReader(f))
                require([int(r['run_local_parent_id']) for r in cls] == list(map(int, ids)), f'{name}: scilpy score order differs')
                scil_score = np.array([float(r['hierarchy_depth_score']) for r in cls])
                scil_keep = np.isin(ids, scil_keep_ids)
                require(np.array_equal(scil_keep, scil_score >= 0.5), f'{name}: scilpy scores disagree with accepted IDs')

                lengths = np.asarray(list(length(tracks)), dtype=float)
                entry = {'subject': subject, 'session': session, 'source': source, 'repeat': repeat,
                         'input_count': int(len(ids)), 'scilpy_retained': int(scil_keep.sum()),
                         'min_length_mm': float(lengths.min()), 'n_length_le_40mm': int((lengths <= 40).sum())}
                try:
                    cci = np.asarray(cluster_confidence(tracks, max_mdf=MAX_MDF, subsample=SUBSAMPLE, power=POWER), dtype=float)
                except ValueError as e:   # DIPY guard (short or identical streamlines): report, do not work around
                    entry.update(status='non_estimable', reason=str(e))
                    summary_pools[name] = entry
                    print(f'{name}: NON-ESTIMABLE: {e}', flush=True)
                    continue
                require(all(np.array_equal(a, b) for a, b in zip(before, tracks)), f'{name}: DIPY changed the input coordinates')
                require(cci.shape == (len(ids),) and np.all(np.isfinite(cci)) and np.all(cci >= 0), f'{name}: invalid CCI')
                mine = independent_cci(before)
                rel = float(np.max(np.abs(mine - cci) / np.maximum(1.0, np.abs(cci))))
                require(rel < 1e-3, f'{name}: independent CCI differs from DIPY (max relative {rel:.2e})')
                keep1 = cci >= KEEP_AT
                partition_same = bool(np.array_equal(keep1, mine >= KEEP_AT))

                k = int(scil_keep.sum())
                order = np.lexsort((ids, -cci))            # highest CCI first; ties -> lower run-local ID
                keep2 = np.zeros(len(ids), bool)
                keep2[order[:k]] = True
                ties_at_cut = int(np.sum(cci == cci[order[k - 1]])) - 1 if 0 < k < len(ids) else 0
                rho = float(spearmanr(cci, scil_score).correlation) if len(np.unique(scil_score)) > 1 else None

                def table(a, b):
                    return {'both_kept': int((a & b).sum()), 'dipy_only_kept': int((a & ~b).sum()),
                            'scilpy_only_kept': int((~a & b).sum()), 'both_rejected': int((~a & ~b).sum())}
                rej1, rej2, rejs = ~keep1, ~keep2, ~scil_keep
                entry.update(
                    status='estimable', d1_retained=int(keep1.sum()), d2_retained=int(keep2.sum()),
                    d1_retained_fraction=float(keep1.mean()), scilpy_retained_fraction=float(scil_keep.mean()),
                    cci_min=float(cci.min()), cci_median=float(np.median(cci)), cci_max=float(cci.max()),
                    n_cci_zero=int((cci == 0).sum()), n_cci_within_1pct_of_threshold=int(np.sum(np.abs(cci - KEEP_AT) < 0.01)),
                    independent_cci_max_relative_difference=rel, independent_partition_identical=partition_same,
                    d2_ties_at_cut=ties_at_cut, spearman_cci_vs_scilpy_score=rho,
                    d1_vs_scilpy=table(keep1, scil_keep), d1_vs_scilpy_kappa=kappa(keep1, scil_keep),
                    d1_rejected_jaccard=(float((rej1 & rejs).sum() / (rej1 | rejs).sum()) if (rej1 | rejs).any() else None),
                    d2_vs_scilpy=table(keep2, scil_keep), d2_vs_scilpy_kappa=kappa(keep2, scil_keep),
                    d2_rejected_overlap=int((rej2 & rejs).sum()),
                    d2_rejected_overlap_expected_by_chance=float(rejs.sum() ** 2 / len(ids)))
                require(int(keep1.sum() + rej1.sum()) == len(ids) and int(keep2.sum()) == k, f'{name}: partition failure')
                np.savez_compressed(OUT / 'pools' / f'{name}.npz', run_local_id=ids, cci_dipy=cci, cci_independent=mine,
                                    length_mm=lengths, keep_d1=keep1, keep_d2=keep2, keep_scilpy=scil_keep,
                                    scilpy_hierarchy_score=scil_score)
                summary_pools[name] = entry
                rows.append({k_: v for k_, v in entry.items() if not isinstance(v, dict)})
                print(f"{name}: n={len(ids)}  scilpy {scil_keep.sum()}  D1 {keep1.sum()}  kappa(D1,scilpy) "
                      f"{entry['d1_vs_scilpy_kappa'] if entry['d1_vs_scilpy_kappa'] is None else round(entry['d1_vs_scilpy_kappa'], 3)}"
                      f"  rho {None if rho is None else round(rho, 3)}  indep.rel.diff {rel:.1e}", flush=True)

    for path, digest in X.LINEAGE.items():
        require(sha256(path) == digest, f'Input changed during run: {path}')
    with (OUT / 'dipy_filter_by_pool.csv').open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    site = Path(dipy.__file__).parent
    code = {str(p): sha256(p) for p in [site / 'tracking/streamline.py', *sorted(site.glob('tracking/distances*.so')),
                                        *sorted(site.glob('tracking/streamlinespeed*.so')),
                                        EXT / 'scripts/ext_common.py', Path(__file__).resolve()]}
    est = [e for e in summary_pools.values() if e['status'] == 'estimable']
    (OUT / 'input_lineage_step1.json').write_text(json.dumps({'sha256': dict(sorted(X.LINEAGE.items()))}, indent=1) + '\n')
    (OUT / 'dipy_filter_summary.json').write_text(json.dumps({
        'status': 'COMPLETE_DIPY_CCI_FILTER' if len(est) == 20 else 'INCOMPLETE_SOME_POOLS_NON_ESTIMABLE',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'spec_sha256': SPEC_SHA,
        'method': {'function': 'dipy.tracking.streamline.cluster_confidence', 'max_mdf_mm': MAX_MDF, 'subsample': SUBSAMPLE,
                   'power': POWER, 'override': False, 'D1_rule': 'keep CCI >= 1 (DIPY example)',
                   'D2_rule': 'keep the k highest-CCI paths, k = scilpy alpha 0.5 retained count; ties -> lower run-local ID',
                   'length_prefilter_applied': False, 'input': 'qc/retained_full_parents.tck, original order and coordinates'},
        'software': {'python': sys.version.split()[0], 'dipy': dipy.__version__, 'numpy': np.__version__, 'nibabel': nib.__version__},
        'code_sha256': code, 'pools_estimable': len(est),
        'totals': {'input': sum(e['input_count'] for e in est), 'scilpy_retained': sum(e['scilpy_retained'] for e in est),
                   'd1_retained': sum(e['d1_retained'] for e in est), 'd2_retained': sum(e['d2_retained'] for e in est)},
        'all_independent_partitions_identical': all(e['independent_partition_identical'] for e in est),
        'outputs_written_inside_run_directories': False,
        'scope': 'Post hoc sensitivity analysis. Agreement between filters does not validate individual paths.',
        'pools': summary_pools}, indent=1) + '\n')
    print(json.dumps({'pools_estimable': len(est), 'totals': {'input': sum(e['input_count'] for e in est),
          'scilpy': sum(e['scilpy_retained'] for e in est), 'D1': sum(e['d1_retained'] for e in est)}}))


if __name__ == '__main__':
    main()
