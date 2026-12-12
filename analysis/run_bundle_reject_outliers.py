#!/usr/bin/env python3
"""Run the exact released scil_bundle_reject_outliers CLI as a separate diagnostic.

All six ORIGINAL PP/PT primary exports are used, not winding-filtered subsets.
Official CLI outputs are checked against original IDs/trajectories; separate
exact-original parent exports provide a lossless lineage for any later review.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import warnings

sys.dont_write_bytecode = True
import nibabel as nib
import numpy as np
from qc_existing_parent_streamlines import (
    BASE, PROJECT, RELEASE, RELEASE_COMMIT, CASES, require, sha, write_json,
    validate_bundle, verify_export_endpoints, write_exact_tracks,
)

_cache = Path(tempfile.gettempdir())/'psych115_scilpy_mpl_cache'
_cache.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(_cache))

METHOD = {
    'cli_module': 'scilpy.cli.scil_bundle_reject_outliers', 'alpha': .6,
    'internal_resampled_points': 12, 'nominal_shuffle_iterations': 30,
    'implemented_orderings_in_final_summary': 29, 'internal_randomstate_seed': 1234,
    'minimum_QB_distance_mm': .5, 'threshold_divisor': 1.2, 'fast_approx': False,
    'initial_QB_distance': 'half the minimum axis extent of the full input bundle bounding box',
    'recursive_cluster_size_rule': 'only clusters with strictly more than 10 streamlines continue',
    'alpha_meaning': 'dimensionless normalized mean hierarchy-depth cutoff; not mm, outlier probability, p value, or fraction removed',
    'outlier_rule': 'finite score <0.6; inlier score >=0.6',
    'small_bundle_rule': 'Execute identical CLI, but N<=10 with nonempty hierarchy is mechanically all-retained and uninformative for outlier discrimination.',
    'invalid_score_rule': 'Do not run CLI if score is nonfinite or ID partition incomplete; report non-estimable without changing defaults.',
    'input_order_and_orientation': 'Preserve original export order and each complete streamline direction; no uniformization, shuffle, cutting, or smoothing before CLI.',
    'previous_winding_filter_applied': False, 'primary_metrics_recomputed': False,
    'CLI_coordinate_match_absolute_tolerance_mm': .0001,
    'lineage_exports': 'Output original loaded coordinates selected by verified local IDs; exact reload equality required.',
}
SOURCE_FILES = ['cli/scil_bundle_reject_outliers.py', 'tractanalysis/bundle_operations.py',
                'io/streamlines.py', 'io/utils.py']
DEPENDENCY_MODULES = ['dipy.segment.clustering', 'dipy.segment.clustering_algorithms',
                      'dipy.segment.featurespeed', 'dipy.segment.metricspeed',
                      'dipy.tracking.streamlinespeed']
PAPER = 'https://cds.ismrm.org/protected/15MProceedings/PDFfiles/2844.pdf'


def package_versions():
    return {p: importlib.metadata.version(p) for p in ['scilpy', 'dipy', 'numpy', 'scipy', 'nibabel']}


def runtime_checks(protocol=None):
    from scilpy.tractanalysis import bundle_operations as backend
    from scilpy.cli import scil_bundle_reject_outliers as cli
    require(importlib.metadata.version('scilpy') == '2.3.0', 'Wrong scilpy release')
    defaults = inspect.signature(backend.remove_outliers_qb).parameters
    require(defaults['nb_points'].default == 12 and defaults['nb_samplings'].default == 30 and
            defaults['fast_approx'].default is False, 'Official wrapper defaults changed')
    h = inspect.signature(backend.outliers_removal_using_hierarchical_quickbundles).parameters
    require(h['sampling_seed'].default == 1234 and h['min_threshold'].default == .5 and
            h['nb_samplings_max'].default == 30 and h['nb_points'].default == 12,
            'Official hierarchy defaults changed')
    require(cli._build_arg_parser().get_default('alpha') == .6, 'Official alpha default changed')
    if protocol is not None:
        require(package_versions() == protocol['software_versions'], 'Frozen software versions changed')
        for relative in SOURCE_FILES:
            module = importlib.import_module('scilpy.'+relative[:-3].replace('/', '.'))
            require(sha(module.__file__) == protocol['source_sha256'][str(RELEASE/'src/scilpy'/relative)],
                    'Imported released source differs: '+relative)
        require(all(sha(p) == h for p, h in protocol['dependency_binary_or_source_sha256'].items()),
                'DIPY compiled/source algorithm changed')
        for name in DEPENDENCY_MODULES:
            actual = str(Path(importlib.import_module(name).__file__).resolve())
            require(actual in protocol['dependency_binary_or_source_sha256'] and
                    sha(actual) == protocol['dependency_binary_or_source_sha256'][actual],
                    'Imported DIPY backend differs from pinned file: '+name)
    return backend


def prepare_protocol(path):
    require(not path.exists(), 'Draft exists; refuse overwrite')
    runtime_checks()
    old_path = BASE/'config/existing_parent_qc_protocol.frozen.json'
    old = json.loads(old_path.read_text())
    require(old['status'] == 'frozen_before_diagnostic_execution', 'Missing original input manifest')
    require([c['subject'] for c in old['cases']] == list(CASES), 'Unexpected original cases')
    require(all(sha(p) == h for p, h in old['input_sha256'].items()), 'Original pilot input changed')
    modules = [importlib.import_module(name) for name in DEPENDENCY_MODULES]
    protocol = {'status': 'draft_requires_root_freeze', 'execution_authorized': False,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'reject_outliers_outputs_seen_before_freeze': False, 'earlier_pilot_and_winding_results_known': True,
        'cases': old['cases'], 'input_sha256': old['input_sha256'],
        'source_input_manifest': str(old_path), 'source_input_manifest_sha256': sha(old_path),
        'driver_sha256': sha(__file__), 'helper_sha256': sha(BASE/'scripts/qc_existing_parent_streamlines.py'),
        'release_commit': RELEASE_COMMIT, 'software_versions': package_versions(),
        'source_sha256': {str(RELEASE/'src/scilpy'/f): sha(RELEASE/'src/scilpy'/f) for f in SOURCE_FILES},
        'dependency_binary_or_source_sha256': {str(Path(m.__file__).resolve()): sha(m.__file__) for m in modules},
        'dependency_constraint_exception': old.get('dependency_constraint_exception'),
        'method': METHOD, 'output_directory': str(BASE/'results/bundle_reject_outliers_alpha_0p6'),
        'root_owned_followup_plan_not_executed_by_this_driver': {
            'comparison': 'Original primary full-parent pools versus this tool retained pools only; never stack earlier winding flags.',
            'scope': 'All three participants; primary 2-mm endpoint capture and 2-mm native geodesic footprint only.',
            'matched_count_per_source_per_condition': 'min(n_original_PP,n_original_PT,n_retained_PP,n_retained_PT)',
            'sampling_repeats': 200, 'random_seed': 115, 'minimum_unique_streamlines_per_source': 20,
            'sampling_implementation': 'Stable original parent-ID ordering; reset NumPy default_rng(115) separately before and after; sample each source without replacement at common m for 200 draws. Unchanged pools yield identical samples.',
            'methods': 'Same frozen native-area coverage, MFG/IFG targets, contrast and secondary Jaccard helpers.',
            'non_estimable_rule': 'Missing/insufficient support yields null metrics, not zero; report all counts.',
            'output_directory': str(BASE/'results/outlier_endpoint_sensitivity_common_m'),
            'interpretation': 'Post-pilot shape-filter sensitivity with computational subsampling ranges, not population confidence intervals or paired statistical inference. Original results preserved.'},
        'paper': PAPER,
        'paper_scope_note': 'The 2015 paper motivates hierarchical QB but its probability/convergence model is not identical to this release code. No paper accuracy percentage is transferred to these data.',
        'interpretation': 'Separate default shape-clustering diagnostic, not anatomical ground truth or improved/new reconstruction. All participants/sources reported regardless of outcome.'}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, protocol)
    print('Draft:', path, flush=True)


def validate_scores_and_partition(scores, outliers, inliers, count):
    scores = np.asarray(scores, dtype=float)
    require(scores.shape == (count,) and np.isfinite(scores).all(), 'non_estimable_nonfinite_hierarchy_scores')
    require(np.all((scores >= 0) & (scores <= 1+1e-12)), 'Invalid normalized hierarchy score')
    outliers, inliers = np.asarray(outliers), np.asarray(inliers)
    require(np.issubdtype(outliers.dtype, np.integer) and np.issubdtype(inliers.dtype, np.integer),
            'Noninteger backend indices')
    require(np.array_equal(outliers, np.flatnonzero(scores < .6)) and
            np.array_equal(inliers, np.flatnonzero(scores >= .6)), 'Backend classification differs from default alpha rule')
    require(np.array_equal(np.sort(np.r_[outliers, inliers]), np.arange(count)), 'Incomplete/duplicated parent partition')


def cli_command(input_path, reference_path, retained_path, rejected_path):
    return [sys.executable, '-m', METHOD['cli_module'], str(input_path), str(retained_path),
            '--reference', str(reference_path), '--remaining_bundle', str(rejected_path),
            '--alpha', '0.6', '--display_counts', '-v', 'INFO']


def reconcile_cli_output(path, original, expected_indices, tolerance=.0001):
    """Expected indices come from an independent replay; preserve duplicates by order."""
    expected_indices = np.asarray(expected_indices, dtype=int)
    if len(expected_indices) == 0:
        require(not path.exists(), 'Official CLI unexpectedly wrote an empty-class file')
        return {'status': 'not_written_by_official_tool_empty_class', 'count': 0,
                'maximum_coordinate_difference_mm': 0., 'coordinates_exact': True}
    require(path.is_file(), 'Official CLI did not write nonempty class')
    loaded = nib.streamlines.load(str(path), lazy_load=False).tractogram
    require(np.array_equal(loaded.affine_to_rasmm, np.eye(4)), 'CLI output not scanner RAS mm')
    tracks = loaded.streamlines
    require(len(tracks) == len(expected_indices), 'CLI output count differs from backend selection')
    maximum, exact = 0., True
    for emitted, index in zip(tracks, expected_indices):
        source = original[int(index)]
        require(emitted.shape == source.shape, 'CLI resampled or cut original trajectory')
        require(np.isfinite(emitted).all(), 'CLI output has nonfinite coordinates')
        delta = float(np.max(np.abs(np.asarray(emitted, float)-np.asarray(source, float))))
        maximum = max(maximum, delta)
        exact = exact and np.array_equal(emitted, source)
        require(delta <= tolerance, 'CLI output does not match original parent coordinates/order')
    return {'status': 'verified_against_original_parent_indices', 'count': len(tracks),
            'maximum_coordinate_difference_mm': maximum, 'coordinates_exact': bool(exact)}


def run_protocol(path, digest):
    require(sha(path) == digest, 'Frozen outlier protocol hash mismatch')
    p = json.loads(path.read_text())
    require(p['status'] == 'frozen_before_reject_outliers_execution' and p['execution_authorized'] is True and
            p['reject_outliers_outputs_seen_before_freeze'] is False, 'No frozen authorization')
    require(p['method'] == METHOD and p['driver_sha256'] == sha(__file__) and
            p['helper_sha256'] == sha(BASE/'scripts/qc_existing_parent_streamlines.py') and
            p['release_commit'] == RELEASE_COMMIT, 'Method, code or release changed')
    require([x['subject'] for x in p['cases']] == list(CASES) and
            all(CASES[x['subject']] == x['session'] for x in p['cases']), 'Participant identity mismatch')
    frozen = {**p['input_sha256'], **p['source_sha256'], **p['dependency_binary_or_source_sha256'],
              p['source_input_manifest']: p['source_input_manifest_sha256']}
    require(all(sha(f) == h for f, h in frozen.items()), 'Frozen input changed')
    backend = runtime_checks(p)
    out = BASE/'results/bundle_reject_outliers_alpha_0p6'
    require(Path(p['output_directory']) == out and not out.exists(), 'Output exists or unexpected path')
    out.mkdir(parents=True)
    outputs, reports, rows = [], [], []
    for case in p['cases']:
        sid, session = case['subject'], case['session']
        case_out = out/sid; case_out.mkdir()
        with np.load(case['primary_pairs'], allow_pickle=False) as z:
            pairs = {k: z[k] for k in z.files}
        for source, source_code in [('PP', 1), ('PT', 2)]:
            entry = case['sources'][source]
            loaded = nib.streamlines.load(entry['path'], lazy_load=False).tractogram
            require(np.array_equal(loaded.affine_to_rasmm, np.eye(4)), 'Unexpected original TCK coordinate transform')
            tracks = loaded.streamlines
            original = [t.copy() for t in tracks]
            ids = np.load(entry['ids_path'], allow_pickle=False)
            validate_bundle(tracks, ids)
            require(len(tracks) == entry['count'], 'Original export count changed')
            verify_export_endpoints(tracks, ids, pairs, source_code)
            points = np.concatenate(original, axis=0)
            extents = np.ptp(points.astype(float), axis=0)
            initial = float(np.min(extents)/2)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                scores = backend.outliers_removal_using_hierarchical_quickbundles(tracks)
                outliers, inliers = backend.remove_outliers_qb(tracks, .6)
            require(all(np.array_equal(a, b) for a, b in zip(original, tracks)), 'Backend changed original input coordinates')
            # Fail closed before CLI if this release cannot form a valid partition.
            try:
                validate_scores_and_partition(scores, outliers, inliers, len(tracks))
            except ValueError as error:
                report = {'subject': sid, 'session': session, 'source': source, 'status': 'NON_ESTIMABLE_BACKEND_PARTITION',
                          'reason': str(error), 'original_parent_count': len(tracks), 'CLI_executed': False,
                          'original_parent_ids': ids.tolist(), 'initial_QB_threshold_mm': initial}
                reports.append(report)
                print(sid, source, report['status'], flush=True)
                continue
            retained_path = case_out/f'{source}_CLI_retained.tck'
            rejected_path = case_out/f'{source}_CLI_rejected.tck'
            command = cli_command(entry['path'], case['reference'], retained_path, rejected_path)
            completed = subprocess.run(command, text=True, capture_output=True, timeout=300, check=False)
            log_path = case_out/f'{source}_official_CLI.log'
            log_path.write_text('COMMAND_ARGUMENTS='+json.dumps(command)+'\nSTDOUT\n'+completed.stdout+'\nSTDERR\n'+completed.stderr)
            outputs.append(log_path)
            require(completed.returncode == 0, 'Official outlier CLI failed; inspect '+str(log_path))
            counts = json.loads(completed.stdout)
            require(counts == {'streamline_count_before_filtering': len(tracks),
                               'streamline_count_after_filtering': len(inliers)}, 'CLI reported counts disagree')
            cli_checks = {}
            for label, local_ids, official_path in [('retained', inliers, retained_path), ('rejected', outliers, rejected_path)]:
                cli_checks[label] = reconcile_cli_output(official_path, original, local_ids)
                if official_path.exists():
                    outputs.append(official_path)
                # These are lossless original-parent lineage files, clearly distinct from raw CLI output.
                full_path = case_out/f'{source}_{label}_original_full_parents.tck'
                id_path = case_out/f'{source}_{label}_original_parent_ids.npy'
                write_exact_tracks(full_path, original, local_ids)
                np.save(id_path, ids[local_ids]); outputs.extend([full_path, id_path])
            for i, parent in enumerate(ids):
                rows.append({'subject': sid, 'session': session, 'source': source, 'local_original_export_index': i,
                    'original_parent_streamline_id': int(parent), 'hierarchy_depth_score': float(scores[i]),
                    'default_alpha': .6, 'classification': 'rejected_shape_outlier' if scores[i] < .6 else 'retained_shape_inlier',
                    'point_count': len(original[i]), 'bundle_n_le_10_mechanically_uninformative': len(tracks) <= 10})
            report = {'subject': sid, 'session': session, 'source': source,
                'status': 'SMALL_BUNDLE_MECHANICALLY_UNINFORMATIVE' if len(tracks) <= 10 else 'COMPLETED_DEFAULT_SHAPE_CLASSIFICATION',
                'original_parent_count': len(tracks), 'retained_count': len(inliers), 'rejected_count': len(outliers),
                'retained_original_parent_ids': ids[inliers].tolist(), 'rejected_original_parent_ids': ids[outliers].tolist(),
                'initial_QB_threshold_mm': initial, 'bbox_axis_extents_mm': extents.tolist(),
                'score_min': float(np.min(scores)), 'score_max': float(np.max(scores)),
                'all_scores_finite': True, 'complete_disjoint_original_ID_partition': True,
                'CLI_executed': True, 'CLI_command': command, 'CLI_exit_code': completed.returncode,
                'CLI_coordinate_reconciliation': cli_checks, 'exact_original_parent_lineage_exports': True,
                'warnings': sorted(set(str(w.message) for w in caught)), 'anatomical_wrong_path_claim': False,
                'earlier_winding_filter_used': False, 'primary_metrics_changed': False}
            reports.append(report)
            print(sid, source, 'retained', len(inliers), '/', len(tracks), 'rejected', len(outliers), report['status'], flush=True)
    csv_path = out/'parent_default_outlier_classification.csv'
    with csv_path.open('w', newline='') as f:
        fields = ['subject', 'session', 'source', 'local_original_export_index', 'original_parent_streamline_id',
                  'hierarchy_depth_score', 'default_alpha', 'classification', 'point_count', 'bundle_n_le_10_mechanically_uninformative']
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    outputs.append(csv_path)
    require(sha(path) == digest and all(sha(f) == h for f, h in frozen.items()), 'Original/protocol input changed during run')
    report = {'status': ('COMPLETE_DEFAULT_OUTLIER_DIAGNOSTIC' if all(r['CLI_executed'] for r in reports)
                        else 'PARTIAL_NON_ESTIMABLE_BACKEND_REPORTED'),
        'created_utc': datetime.now(timezone.utc).isoformat(), 'protocol_path': str(path), 'protocol_sha256': digest,
        'driver_sha256': sha(__file__), 'software_versions': package_versions(), 'release_commit': RELEASE_COMMIT,
        'dependency_constraint_exception': p.get('dependency_constraint_exception'),
        'input_sha256': frozen, 'output_sha256': {str(f): sha(f) for f in outputs}, 'method': METHOD,
        'results': reports, 'paper': PAPER, 'paper_scope_note': p['paper_scope_note'],
        'original_pilot_or_winding_outputs_modified': False, 'new_reconstruction_performed': False,
        'primary_endpoint_assignment_or_metrics_changed': False, 'route_visual_review_performed': False,
        'interpretation': 'Shape rarity relative to each input bundle; retained dense errors and rejected real minority branches are possible. A no-rejection result for N<=10 is mechanically uninformative.'}
    write_json(out/'summary.json', report)
    print('Complete:', out/'summary.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-protocol', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--protocol-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.prepare_protocol:
        require(not args.execute and not args.protocol, 'Preparation cannot execute participant tool')
        prepare_protocol(args.prepare_protocol.resolve())
    else:
        require(args.execute and args.protocol and args.protocol_sha256, 'Explicit frozen protocol+hash and --execute required')
        run_protocol(args.protocol.resolve(), args.protocol_sha256)


if __name__ == '__main__':
    main()
