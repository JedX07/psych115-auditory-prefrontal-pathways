#!/path/to/home/fsl/bin/python3
"""Matched-count PP/PT endpoint stability over two independent tracking repeats.

Input records explicitly identify participant/source/repeat and separate each
run-local parent-ID namespace. No original whole-brain analysis is pooled here.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
BRANCH = Path(__file__).resolve().parents[1]
PROJECT = BRANCH.parent
sys.path.insert(0, str(PROJECT / 'scripts'))
sys.path.insert(0, str(PROJECT / 'anatomical_qc_2026-11-28/scripts'))
import nibabel as nib
import numpy as np
from run_s003_pathway_pilot import sha256, write_json
from surface_metrics import vertex_areas_mm2
from summarize_s003_pathway_pilot import (D_NAMES, V_NAMES, PP_NAME, PT_NAME,
    METRIC_NAMES, graph_from_mesh, summarize_draws, validate_pairings)
from summarize_endpoint_comparison import Footprints

CASES = {'7T_s026': 'SESSION_S026', '7T_s029': 'SESSION_S029', '7T_s030': 'SESSION_S030'}
FLOOR, DRAWS, SEED = 20, 200, 115
HELPERS = {
    PROJECT / 'scripts/surface_metrics.py': '5ff27504781f73138ea82b774794ab2a3d8b2cc84d5c40713aa546c66adcc474',
    PROJECT / 'scripts/summarize_s003_pathway_pilot.py': '79aa8e6cc855c9e774d58a104010465b2f41ef411df13426e645d5ddd4c2d283',
    PROJECT / 'anatomical_qc_2026-11-28/scripts/summarize_endpoint_comparison.py': '0d75651cbc6a7b4336932ef44af6a7309c8571919f6c40a1118bb6c381a18f7e',
}


def require(value, message):
    if not value:
        raise ValueError(message)


def checked_path(record, checked):
    record = {'path': str(record)} if isinstance(record, (str, Path)) else record
    path = Path(record['path'])
    digest = sha256(path)
    if record.get('sha256'):
        require(digest == record['sha256'], 'Pinned input changed: ' + str(path))
    checked[str(path)] = digest
    return path


def anatomy(subject, checked, frozen_plan):
    path = checked_path(PROJECT / f'results/{subject.removeprefix("7T_")}_pathway_pilot_2026-11-27/frozen_protocol.json', checked)
    protocol = json.loads(path.read_text())
    require(checked[str(path)] == frozen_plan['preserved_original_files'][str(path)], 'Original anatomy protocol changed since pilot freeze')
    require(protocol['subject'] == subject and protocol['session'] == CASES[subject], 'Subject/session mismatch')
    files = protocol['input_files']
    native = checked_path(files['native_white'], checked)
    dkpath = checked_path(files['dk_annotation'], checked)
    dxpath = checked_path(files['destrieux_annotation'], checked)
    vertices, faces = nib.freesurfer.read_geometry(native)
    areas = vertex_areas_mm2(vertices, faces)
    dk, _, dk_names = nib.freesurfer.read_annot(dkpath)
    dx, _, dx_names = nib.freesurfer.read_annot(dxpath)
    dk_names, dx_names = [n.decode() for n in dk_names], [n.decode() for n in dx_names]
    require(len(dk) == len(dx) == len(vertices), 'Annotation/mesh mismatch')
    dorsal, ventral = np.isin(dk, [dk_names.index(n) for n in D_NAMES]), np.isin(dk, [dk_names.index(n) for n in V_NAMES])
    dk_masks = {n: dk == dk_names.index(n) for n in D_NAMES + V_NAMES}
    pp, pt = dx == dx_names.index(PP_NAME), dx == dx_names.index(PT_NAME)
    footprints = Footprints(graph_from_mesh(vertices, faces), areas, dorsal, ventral, dk_masks)
    return vertices, footprints, pp, pt, dorsal, ventral


def verify_run_ancestry(record, phase, subject, source, repeat, checked, plan_digest):
    """Bind labels to canonical run paths and hash-linked mapping/QC outputs."""
    run_dir = BRANCH / 'runs' / subject / source / f'repeat{repeat}'
    path = checked_path(record['pairs'], checked).resolve()
    require(path in [run_dir / 'qc/pairs_capture_2mm.npz', run_dir / 'endpoint_analysis/pairs_capture_2mm.npz'],
            'Pairs path is not the canonical labeled run primary-capture file')
    run_path = checked_path(run_dir / 'run.json', checked)
    run = json.loads(run_path.read_text())
    spec = run['spec']
    require((spec['subject'], spec['session'], spec['source_roi'], spec['repeat'], spec['seed_test']) ==
            (subject, CASES[subject], source, repeat, False), 'Run record differs from manifest identity')
    require(Path(spec['output_directory']).resolve() == run_dir, 'Recorded run directory mismatch')
    require(run['protocol_sha256'] == plan_digest, 'Run protocol is not the frozen pilot protocol')
    complete_path = checked_path(run_dir / 'completion.json', checked)
    complete = json.loads(complete_path.read_text())
    require(complete['status'] == 'COMPLETE_VERIFIED_TRACKING_ONLY', 'Tracking incomplete')
    require(spec['requested_attempts'] == 250000 and complete['validation']['attempted_seeds'] == 250000,
            'Expanded comparison requires exactly250000 attempted seeds in each run')
    mapping_path = checked_path(run_dir / 'endpoint_analysis/mapping_summary.json', checked)
    mapping = json.loads(mapping_path.read_text())
    require((mapping['subject'], mapping['session'], mapping['source'], mapping['repeat']) ==
            (subject, CASES[subject], source, repeat), 'Mapping identity mismatch')
    require(mapping['status'] == 'COMPLETE_TARGETED_SEED_AND_ENDPOINT_MAPPING', 'Mapping incomplete')
    for linked in [run_path, complete_path]:
        require(mapping['input_sha256'][str(linked)] == checked[str(linked)], 'Mapping used a different run record')
    original_pair_path = checked_path(run_dir / 'endpoint_analysis/pairs_capture_2mm.npz', checked)
    require(mapping['output_sha256'][str(original_pair_path)] == checked[str(original_pair_path)], 'Mapped pair output changed')
    qc_path = checked_path(run_dir / 'qc/summary.json', checked)
    qc = json.loads(qc_path.read_text())
    require((qc['subject'], qc['session'], qc['source'], qc['repeat']) ==
            (subject, CASES[subject], source, repeat), 'QC identity mismatch')
    require(qc['status'] in ['COMPLETE_ANATOMICAL_GEOMETRIC_QC', 'PENDING_ANATOMICAL_REVIEW'], 'QC failed')
    require(qc['input_sha256'][str(original_pair_path)] == checked[str(original_pair_path)], 'QC used different mapped parent pool')
    if path.parent.name == 'qc':
        require(qc['output_sha256'][str(path)] == checked[str(path)], 'QC pairs changed')
    if phase == 'anatomical_qc':
        summary = qc
        empty_shape_phase = False
        allowed_ids = [run_dir / 'qc/accepted_ids_capture_2mm.npy', run_dir / 'qc/retained_ids.npy']
    else:
        require(phase in ['scilpy_alpha_0p4', 'scilpy_alpha_0p6'], 'Unsupported comparison phase')
        phase_path = checked_path(run_dir / phase / 'summary.json', checked)
        summary = json.loads(phase_path.read_text())
        require((summary['subject'], summary['session'], summary['source'], summary['repeat']) ==
                (subject, CASES[subject], source, repeat), 'Scilpy run identity mismatch')
        empty_shape_phase = (summary['status'] == 'NON_ESTIMABLE_SHAPE_SENSITIVITY'
                             and summary['reason'] == 'empty_anatomical_QC_pool'
                             and summary['input_count'] == 0
                             and summary['retained_count'] is None
                             and summary['accepted_ids_path'] is None)
        require(summary['status'] == 'COMPLETE_POST_ANATOMICAL_QC_SCILPY_SENSITIVITY' or empty_shape_phase,
                'Scilpy phase failed for a reason other than an empty QC input')
        if empty_shape_phase:
            require(path == run_dir / 'qc/pairs_capture_2mm.npz', 'Empty sensitivity must use same-run QC pair schema')
            with np.load(path, allow_pickle=False) as empty_pairs:
                require(len(empty_pairs['streamline_id']) == 0, 'Reported empty QC input is not empty')
            require(not record.get('accepted_ids'), 'No filtering IDs exist for an empty sensitivity input')
        qc = {**qc, 'sensitivity_status': summary['status'], 'sensitivity_input_count': summary['input_count'],
              'sensitivity_empty_input_no_filtering_performed': empty_shape_phase}
        allowed_ids = [run_dir / phase / 'accepted_ids.npy']
    if record.get('accepted_ids'):
        ids_path = checked_path(record['accepted_ids'], checked).resolve()
        require(ids_path in allowed_ids, 'Accepted IDs are not the same canonical run and phase')
        require(summary['output_sha256'][str(ids_path)] == checked[str(ids_path)], 'Accepted ID output changed')
    else:
        require((phase == 'anatomical_qc' and path.parent.name == 'qc') or empty_shape_phase, 'Explicit phase IDs required')
    return path, original_pair_path, qc


def draw_masks(pools, footprints, m, rng, sampled):
    masks = {}
    for key in [(1, 'PP'), (1, 'PT'), (2, 'PP'), (2, 'PT')]:
        pairs = pools[key]
        rows = np.arange(len(pairs['streamline_id']))
        if len(rows) != m:
            rows = rng.choice(rows, m, replace=False)
        sampled[key].append(pairs['streamline_id'][rows])
        masks[key] = footprints.footprint(pairs['target_vertex'][rows], 2.)
    return masks


def mask_coverage(footprints, mask, region):
    return float(footprints.areas[mask & region].sum() / footprints.areas[region].sum())


def jaccard(footprints, a, b):
    union = float(footprints.areas[a | b].sum())
    require(union > 0, 'Empty footprint union in supported comparison')
    return float(footprints.areas[a & b].sum() / union)


def summarize_rows(rows):
    return {key: summarize_draws([row[key] for row in rows]) for key in rows[0] if key != 'draw'}


def compare(pools, footprints):
    counts = {f'repeat{repeat}_{source}': len(p['streamline_id']) for (repeat, source), p in pools.items()}
    m = min(counts.values())
    result = {'matched_paths_per_run': m, 'pool_counts': counts, 'support_floor': FLOOR,
              'support_floor_is_pragmatic_not_validated': True, 'status': 'estimable' if m >= FLOOR else 'non_estimable'}
    rows, sampled = [], {key: [] for key in pools}
    if m >= FLOOR:
        rng = np.random.default_rng(SEED)
        for draw in range(DRAWS):
            masks = draw_masks(pools, footprints, m, rng, sampled)
            row = {'draw': draw}
            for repeat in [1, 2]:
                values = footprints.metrics(masks[repeat, 'PP'], masks[repeat, 'PT'])
                require(all(v['status'] == 'estimable' for v in values.values()), 'Unsupported footprint')
                row.update({f'repeat{repeat}_{name}': values[name]['value'] for name in METRIC_NAMES})
            contrast = 'PT_minus_PP_dorsal_ventral_contrast'
            c1, c2 = row['repeat1_' + contrast], row['repeat2_' + contrast]
            row['repeat2_minus_repeat1_contrast'] = c2 - c1
            row['absolute_contrast_difference'] = abs(c2 - c1)
            row['contrast_sign_agreement'] = float(np.sign(c1) == np.sign(c2))
            for source in ['PP', 'PT']:
                a, b = masks[1, source], masks[2, source]
                row[source + '_across_repeat_Jaccard'] = jaccard(footprints, a, b)
                for region, mask in [('MFG', footprints.dorsal), ('IFG', footprints.ventral)]:
                    delta = mask_coverage(footprints, b, mask) - mask_coverage(footprints, a, mask)
                    row[f'{source}_{region}_repeat2_minus_repeat1_coverage'] = delta
                    row[f'{source}_{region}_absolute_coverage_difference'] = abs(delta)
            rows.append(row)
        result['metrics'] = summarize_rows(rows)
        result['draws_performed'] = DRAWS
        result['direction_fraction_by_repeat'] = {
            str(repeat): {name: float(np.mean(test([r[f'repeat{repeat}_{contrast}'] for r in rows])))
                         for name, test in [('positive', lambda x: np.asarray(x) > 0), ('zero', lambda x: np.asarray(x) == 0), ('negative', lambda x: np.asarray(x) < 0)]}
            for repeat in [1, 2]}
    else:
        result.update(metrics=None, draws_performed=0,
                      reason='At least one PP/PT-by-repeat pool has fewer than20 unique paths; missing comparison is not zero coverage or absence.')
    return result, rows, sampled


def same_source_comparison(pools, footprints, source):
    """Separate secondary comparison matched only across repeats of one source."""
    a, b = pools[1, source], pools[2, source]
    m = min(len(a['streamline_id']), len(b['streamline_id']))
    result = {'matched_paths_per_run': m, 'status': 'estimable' if m >= FLOOR else 'non_estimable',
              'matching_scope': 'same source across two repeats only; not the PP/PT comparison'}
    if m < FLOOR:
        result.update(metrics=None, draws_performed=0, reason='Fewer than20 paths in one or both repeats')
        return result
    rng = np.random.default_rng(SEED)
    rows = []
    for draw in range(DRAWS):
        masks = []
        for pairs in [a, b]:
            selected = np.arange(len(pairs['streamline_id']))
            if len(selected) != m:
                selected = rng.choice(selected, m, replace=False)
            masks.append(footprints.footprint(pairs['target_vertex'][selected], 2.))
        row = {'draw': draw, 'across_repeat_Jaccard': jaccard(footprints, *masks)}
        for name, region in [('MFG', footprints.dorsal), ('IFG', footprints.ventral)]:
            coverages = [mask_coverage(footprints, mask, region) for mask in masks]
            row[name + '_repeat1_coverage'], row[name + '_repeat2_coverage'] = coverages
            row[name + '_absolute_coverage_difference'] = abs(coverages[1] - coverages[0])
        rows.append(row)
    result.update(metrics=summarize_rows(rows), draws_performed=DRAWS)
    return result


def run(manifest_path, output):
    manifest_path, output = Path(manifest_path), Path(output)
    require(not output.exists(), 'Refusing to overwrite comparison output')
    checked = {}
    for path, digest in HELPERS.items():
        checked_path({'path': str(path), 'sha256': digest}, checked)
    plan_path = checked_path(BRANCH / 'config/protocol.frozen.json', checked)
    plan_digest = checked[str(plan_path)]
    require(plan_digest == (BRANCH / 'config/protocol.sha256').read_text().strip(), 'Pilot protocol checksum mismatch')
    frozen_plan = json.loads(plan_path.read_text())
    checked_path(manifest_path, checked)
    manifest = json.loads(manifest_path.read_text())
    records = manifest['records'] if isinstance(manifest, dict) else manifest
    require(len(records) >= 12, 'Need all 12 participant/source/repeat records')
    group_records = {}
    for record in records:
        subject, source, repeat = record['subject'], record['source'], int(record['repeat'])
        require(subject in CASES and source in ['PP', 'PT'] and repeat in [1, 2], 'Foreign run identity')
        if record.get('session'):
            require(record['session'] == CASES[subject], 'Session mismatch')
        group = record.get('phase', 'anatomical_qc'), subject
        key = repeat, source
        require(key not in group_records.setdefault(group, {}), 'Duplicate run record')
        group_records[group][key] = record
    phases = sorted({phase for phase, _ in group_records})
    require(all((phase, subject) in group_records for phase in phases for subject in CASES), 'Missing participant within phase')
    cases, count_rows, draw_rows, sampled_all = [], [], [], {}
    anatomy_cache = {}
    for (phase, subject), group in sorted(group_records.items()):
        require(set(group) == {(r, s) for r in [1, 2] for s in ['PP', 'PT']}, 'Incomplete repeat/source group')
        if subject not in anatomy_cache:
            anatomy_cache[subject] = anatomy(subject, checked, frozen_plan)
        vertices, footprints, pp, pt, dorsal, ventral = anatomy_cache[subject]
        pools, qc_states = {}, []
        for (repeat, source), record in sorted(group.items()):
            path, original_pair_path, qc_state = verify_run_ancestry(record, phase, subject, source, repeat, checked, plan_digest)
            qc_states.append({'source': source, 'repeat': repeat, 'status': qc_state['status'], 'pending_union': qc_state['pending_union'],
                              'sensitivity_status': qc_state.get('sensitivity_status'),
                              'sensitivity_empty_input_no_filtering_performed': qc_state.get('sensitivity_empty_input_no_filtering_performed', False)})
            with np.load(path, allow_pickle=False) as z:
                pairs = {key: z[key] for key in z.files}
            with np.load(original_pair_path, allow_pickle=False) as z:
                original_pairs = {key: z[key] for key in z.files}
            require(set(pairs) == set(original_pairs), 'Pair schema differs from original same-run mapping')
            require(np.all(pairs['streamline_id'] >= 0), 'Negative parent IDs')
            lookup = {int(parent): i for i, parent in enumerate(original_pairs['streamline_id'])}
            require(all(int(parent) in lookup for parent in pairs['streamline_id']), 'Foreign same-run parent IDs')
            original_rows = np.asarray([lookup[int(parent)] for parent in pairs['streamline_id']], dtype=int)
            require(all(np.array_equal(values, original_pairs[key][original_rows]) for key, values in pairs.items()),
                    'Pairs differ from exact same-run parent mapping')
            validate_pairings(pairs, 2., len(vertices), pp, pt, dorsal | ventral)
            require(np.all(pairs['source_code'] == {'PP': 1, 'PT': 2}[source]), 'Cross-source record')
            require(np.array_equal(pairs['target_code'], np.where(dorsal[pairs['target_vertex']], 3, 4)), 'Target code/vertex mismatch')
            if record.get('accepted_ids'):
                ids = np.load(checked_path(record['accepted_ids'], checked), allow_pickle=False)
                require(ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer) and len(np.unique(ids)) == len(ids), 'Invalid accepted IDs')
                require(np.isin(ids, pairs['streamline_id']).all(), 'Accepted IDs outside same-run pair pool')
                selected = np.isin(pairs['streamline_id'], ids)
                pairs = {key: values[selected] for key, values in pairs.items()}
            order = np.argsort(pairs['streamline_id'], kind='stable')
            pairs = {key: values[order] for key, values in pairs.items()}
            pools[repeat, source] = pairs
            m = len(pairs['streamline_id'])
            counts = {'subject': subject, 'session': CASES[subject], 'phase': phase, 'source': source, 'repeat': repeat,
                      'unique_run_local_parents': m, 'MFG_count': int(np.sum(pairs['target_code'] == 3)),
                      'IFG_count': int(np.sum(pairs['target_code'] == 4))}
            counts['MFG_endpoint_fraction'] = counts['MFG_count'] / m if m else None
            mask = footprints.footprint(pairs['target_vertex'], 2.)
            counts['raw_MFG_coverage'] = mask_coverage(footprints, mask, footprints.dorsal) if m else None
            counts['raw_IFG_coverage'] = mask_coverage(footprints, mask, footprints.ventral) if m else None
            counts['raw_footprint_mm2'] = float(footprints.areas[mask].sum()) if m else None
            count_rows.append(counts)
        common, rows, sampled = compare(pools, footprints)
        cases.append({'subject': subject, 'session': CASES[subject], 'phase': phase,
                      'common_four_run_matched': common,
                      'anatomical_QC_run_states': qc_states,
                      'pending_anatomical_review': any(q['pending_union'] > 0 for q in qc_states),
                      'same_source_repeat_secondary': {source: same_source_comparison(pools, footprints, source) for source in ['PP', 'PT']},
                      'target_area_mm2': {'MFG': float(footprints.areas[footprints.dorsal].sum()), 'IFG': float(footprints.areas[footprints.ventral].sum())}})
        draw_rows.extend({'subject': subject, 'phase': phase, 'matched_paths_per_run': common['matched_paths_per_run'], **row} for row in rows)
        for (repeat, source), ids in sampled.items():
            sampled_all[f'{phase}__{subject}__{source}__repeat{repeat}'] = np.asarray(ids, dtype=np.int64).reshape(-1, common['matched_paths_per_run']) if common['matched_paths_per_run'] else np.empty((0, 0), dtype=np.int64)
    require(all(sha256(p) == h for p, h in checked.items()), 'Input changed during comparison')
    output.mkdir(parents=True)
    outputs = []
    for name, rows in [('endpoint_counts.csv', count_rows), ('matched_subsampling_draws.csv', draw_rows)]:
        path = output / name
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ['subject', 'phase', 'status'])
            writer.writeheader()
            writer.writerows(rows)
        outputs.append(path)
    ids_path = output / 'sampled_run_local_ids.npz'
    np.savez_compressed(ids_path, **sampled_all)
    outputs.append(ids_path)
    summary = {
        'status': 'COMPLETE_MATCHED_REPEAT_COMPARISON', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': sha256(__file__), 'input_sha256': checked, 'cases': cases,
        'units': {'coverage': 'fraction of target surface area', 'contrast_and_coverage_difference': 'fraction; multiply by100 for percentage points', 'overlap': 'area-weighted Jaccard fraction'},
        'primary_matching': 'Within each participant and phase, common m=min(PP1,PT1,PP2,PT2); all four runs sampled without replacement at that m.',
        'endpoint_definition': '2mm terminal capture,2mm fixed successful-seed gate,2mm native white graph footprint; anatomical QC inputs supplied separately.',
        'subsampling': {'draws': DRAWS, 'seed': SEED, 'support_floor': FLOOR, 'rng_order': 'repeat1PP,repeat1PT,repeat2PP,repeat2PT; sorted run-local IDs'},
        'interpretation': 'Two repeats measure computational consistency under identical tracking conditions, not population reliability. Subsampling ranges are not population confidence intervals. No binary stability threshold is imposed after seeing outcomes.',
        'raw_counts_scope': 'Counts and raw coverage are descriptive and count-dependent; paths are not axons or independent participants.',
        'sampling_condition': '250000-attempt targeted GMWMI condition only; not pooled with the10000-attempt pilot or original whole-brain counts.',
        'output_sha256': {str(p): sha256(p) for p in outputs},
    }
    write_json(output / 'repeat_comparison_summary.json', summary)
    print(json.dumps({'status': summary['status'], 'groups': len(cases), 'output': str(output)}), flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    run(a.manifest, a.output)
