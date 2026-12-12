#!/usr/bin/env python3
"""Preserve the original endpoint estimands across explicit QC/filter ID subsets.

No tractography, endpoint reassignment, anatomical decisions, or ID filtering is
performed here. The input manifest supplies independently prepared original-parent
ID lists. Raw areas are descriptive/count-dependent. Quantitative comparisons use
the existing support floor and matched-count computational subsampling protocol.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
BRANCH = Path(__file__).resolve().parents[1]
PROJECT = BRANCH.parent
sys.path.insert(0, str(PROJECT / 'scripts'))
import nibabel as nib
import numpy as np
from surface_metrics import participant_metrics, vertex_areas_mm2
from summarize_s003_pathway_pilot import (
    D_NAMES, V_NAMES, PP_NAME, PT_NAME, METRIC_NAMES, require, sha,
    graph_from_mesh, bounded_graph_distances, posterior_half_by_area,
    translate_backend, summarize_draws, validate_pairings,
)

CASES = {'7T_s026': 'SESSION_S026', '7T_s029': 'SESSION_S029', '7T_s030': 'SESSION_S030'}
PHASES = ['original', 'anatomical_qc', 'scilpy_alpha_0p4', 'scilpy_alpha_0p6']
HELPERS = {
    PROJECT / 'scripts/summarize_s003_pathway_pilot.py': '79aa8e6cc855c9e774d58a104010465b2f41ef411df13426e645d5ddd4c2d283',
    PROJECT / 'scripts/surface_metrics.py': '5ff27504781f73138ea82b774794ab2a3d8b2cc84d5c40713aa546c66adcc474',
}
VARIANTS = [
    {'id': 'primary', 'capture_mm': 2., 'footprint_mm': 2., 'PT_extent': 'whole'},
    {'id': 'capture_1mm', 'capture_mm': 1., 'footprint_mm': 2., 'PT_extent': 'whole'},
    {'id': 'capture_3mm', 'capture_mm': 3., 'footprint_mm': 2., 'PT_extent': 'whole'},
    {'id': 'footprint_1mm', 'capture_mm': 2., 'footprint_mm': 1., 'PT_extent': 'whole'},
    {'id': 'footprint_3mm', 'capture_mm': 2., 'footprint_mm': 3., 'PT_extent': 'whole'},
    {'id': 'posterior_PT', 'capture_mm': 2., 'footprint_mm': 2., 'PT_extent': 'posterior_half_area'},
]
SUPPORT_FLOOR, DRAWS, RANDOM_SEED = 20, 200, 115


def write_csv(path, rows, fieldnames=None):
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def unavailable(reason):
    return {name: {'status': 'non_estimable', 'mean': None, 'median': None,
                   'p2_5': None, 'p97_5': None, 'reason': reason}
            for name in METRIC_NAMES}


def validate_ids(ids, allowed, label):
    ids, allowed = np.asarray(ids), np.asarray(allowed)
    require(ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer)
            and np.all(ids >= 0) and len(np.unique(ids)) == len(ids),
            'Invalid/duplicate original parent IDs: ' + label)
    require(np.isin(ids, allowed).all(), 'Foreign source or radius parent ID: ' + label)
    return np.sort(ids, kind='stable')


def build_pools(pairs, phase_ids, posterior_mask=None):
    parent, source = pairs['streamline_id'], pairs['source_code']
    require(len(np.unique(parent)) == len(parent), 'Duplicate original parent IDs')
    pools = {}
    for phase, source_ids in phase_ids.items():
        pools[phase] = {}
        for name, code in [('PP', 1), ('PT', 2)]:
            allowed = parent[source == code]
            ids = validate_ids(source_ids[name], allowed, phase + '/' + name)
            rows = np.flatnonzero((source == code) & np.isin(parent, ids))
            if posterior_mask is not None and name == 'PT':
                rows = rows[posterior_mask[pairs['source_vertex'][rows]]]
            rows = rows[np.argsort(parent[rows], kind='stable')]
            pools[phase][name] = rows
    return pools


class Footprints:
    """Graph neighborhoods on the native white mesh, clipped after traversal."""
    def __init__(self, graph, areas, dorsal, ventral, dk_masks):
        domain = dorsal | ventral
        self.domain_ids = np.flatnonzero(domain)
        self.lookup = np.full(len(areas), -1, dtype=np.int32)
        self.lookup[self.domain_ids] = np.arange(len(self.domain_ids))
        self.graph, self.domain = graph, domain
        self.areas = areas[domain]
        self.dorsal, self.ventral = dorsal[domain], ventral[domain]
        self.local_domain = np.ones(len(self.areas), dtype=bool)
        self.dk_masks = {name: mask[domain] for name, mask in dk_masks.items()}
        self.cache = {}

    def footprint(self, target_vertices, radius):
        mask = np.zeros(len(self.domain_ids), dtype=bool)
        for vertex in np.unique(target_vertices):
            key = (int(vertex), float(radius))
            if key not in self.cache:
                ids = np.fromiter(bounded_graph_distances(self.graph, int(vertex), radius), dtype=np.int32)
                self.cache[key] = self.lookup[ids[self.domain[ids]]]
            mask[self.cache[key]] = True
        return mask

    def metrics(self, pp, pt):
        return translate_backend(participant_metrics(
            self.areas, pp, pt, self.dorsal, self.ventral, self.local_domain,
            pitch_reconstruction_valid=True, spatial_reconstruction_valid=True))


def descriptive(pairs, pool, footprints, radius, dk_names_at_vertex):
    """Report all-path areas without implying equal reconstruction support."""
    masks = {name: footprints.footprint(pairs['target_vertex'][rows], radius)
             for name, rows in pool.items()}
    regions = {'MFG': footprints.dorsal, 'IFG': footprints.ventral, **footprints.dk_masks}
    result = {'status': 'descriptive_count_dependent_not_matched_comparison',
              'sources': {}, 'raw_metrics': footprints.metrics(masks['PP'], masks['PT'])}
    for name in ['PP', 'PT']:
        rows = pool[name]
        labels = dk_names_at_vertex[pairs['target_vertex'][rows]]
        regional = {}
        for region, region_mask in regions.items():
            target_area = float(footprints.areas[region_mask].sum())
            occupied = float(footprints.areas[masks[name] & region_mask].sum())
            require(target_area > 0, 'Empty atlas target')
            regional[region] = {'target_area_mm2': target_area, 'occupied_area_mm2': occupied,
                                'coverage_fraction': occupied / target_area if len(rows) else None}
        result['sources'][name] = {
            'unique_original_parent_count': len(rows),
            'MFG_count': int(np.sum(pairs['target_code'][rows] == 3)),
            'IFG_count': int(np.sum(pairs['target_code'][rows] == 4)),
            'DK_parcel_counts': {parcel: int(np.sum(labels == parcel)) for parcel in D_NAMES + V_NAMES},
            'frontal_footprint_area_mm2': float(footprints.areas[masks[name]].sum()),
            'regional_areas': regional,
            'target_surface_distance_mm': None if not len(rows) else {
                'min': float(np.min(pairs['target_distance_mm'][rows])),
                'median': float(np.median(pairs['target_distance_mm'][rows])),
                'max': float(np.max(pairs['target_distance_mm'][rows]))},
        }
    result['intersection_area_mm2'] = float(footprints.areas[masks['PP'] & masks['PT']].sum())
    result['union_area_mm2'] = float(footprints.areas[masks['PP'] | masks['PT']].sum())
    return result


def sample_pool(pairs, pool, footprints, radius, m):
    counts = {name: len(pool[name]) for name in ['PP', 'PT']}
    require(0 <= m <= min(counts.values()), 'Impossible matched sample count')
    result = {'matched_streamlines_per_source': m, 'source_pool_counts': counts,
              'support_floor': SUPPORT_FLOOR, 'draws_planned': DRAWS, 'random_seed': RANDOM_SEED,
              'support_floor_is_pragmatic_not_validated': True,
              'interval_interpretation': 'Finite-tractogram computational subsampling, not a population confidence interval.'}
    if m < SUPPORT_FLOOR:
        result.update(status='non_estimable', draws_performed=0,
                      reason='Fewer than20 unique paths per source at the selected matching count.',
                      metrics=unavailable('insufficient_reconstruction_support'))
        return result, [], {}
    rng = np.random.default_rng(RANDOM_SEED)
    draws, selected = [], {'PP': [], 'PT': []}
    for draw in range(DRAWS):
        chosen = {}
        for name in ['PP', 'PT']:
            candidate = pool[name]
            chosen[name] = candidate if len(candidate) == m else candidate[rng.choice(len(candidate), m, replace=False)]
            selected[name].append(pairs['streamline_id'][chosen[name]])
        masks = {name: footprints.footprint(pairs['target_vertex'][chosen[name]], radius) for name in ['PP', 'PT']}
        values = footprints.metrics(masks['PP'], masks['PT'])
        require(all(v['status'] == 'estimable' for v in values.values()), 'Supported pool has no valid frontal footprint')
        draws.append({'draw': draw, 'matched_streamlines_per_source': m,
                      **{name: values[name]['value'] for name in METRIC_NAMES}})
    result.update(status='estimable', draws_performed=DRAWS,
                  metrics={name: summarize_draws([row[name] for row in draws]) for name in METRIC_NAMES})
    contrast = np.asarray([row['PT_minus_PP_dorsal_ventral_contrast'] for row in draws])
    result['computational_contrast_direction'] = {
        'positive_fraction': float(np.mean(contrast > 0)), 'zero_fraction': float(np.mean(contrast == 0)),
        'negative_fraction': float(np.mean(contrast < 0)),
        'interpretation': 'Subsampling stability, not probability of a biological hypothesis.'}
    return result, draws, {name: np.asarray(values, dtype=np.int64) for name, values in selected.items()}


def compare_variant(pairs, phase_ids, footprints, variant, dk_names_at_vertex, posterior_mask=None):
    pools = build_pools(pairs, phase_ids, posterior_mask)
    phases, draw_rows, sampled = {}, [], {}
    common_m = min(len(pool[name]) for pool in pools.values() for name in ['PP', 'PT'])
    common = {'matching_rule': 'Minimum across all included phase-by-source pools; same m for every phase.',
              'matched_streamlines_per_source': common_m, 'phases': {}}
    for phase, pool in pools.items():
        raw = descriptive(pairs, pool, footprints, variant['footprint_mm'], dk_names_at_vertex)
        phase_m = min(len(pool[name]) for name in ['PP', 'PT'])
        phase_sample, phase_rows, phase_ids_drawn = sample_pool(pairs, pool, footprints, variant['footprint_mm'], phase_m)
        common_sample, common_rows, common_ids = sample_pool(pairs, pool, footprints, variant['footprint_mm'], common_m)
        phases[phase] = {'descriptive': raw, 'within_phase_matched': phase_sample}
        common['phases'][phase] = common_sample
        for scope, rows, ids in [('within_phase', phase_rows, phase_ids_drawn), ('common_m', common_rows, common_ids)]:
            draw_rows.extend({'variant': variant['id'], 'phase': phase, 'matching_scope': scope, **row} for row in rows)
            sampled.update({f"{variant['id']}__{phase}__{scope}__{name}": values for name, values in ids.items()})
    common['status'] = 'estimable' if common_m >= SUPPORT_FLOOR else 'non_estimable'
    common['phase_minus_original_mean'] = {}
    for phase in list(phases)[1:]:
        common['phase_minus_original_mean'][phase] = {
            name: None if common_m < SUPPORT_FLOOR else (
                common['phases'][phase]['metrics'][name]['mean'] - common['phases']['original']['metrics'][name]['mean'])
            for name in METRIC_NAMES}
    return {**variant, 'phases': phases, 'common_m_comparison': common}, draw_rows, sampled


def run(manifest_path, manifest_digest, output):
    checked = {}

    def checked_file(path, digest):
        path = Path(path)
        require(bool(digest) and sha(path) == digest, 'Changed/unpinned input: ' + str(path))
        checked[str(path)] = digest
        return path

    def checked_json(record):
        path = checked_file(record['path'], record['sha256'])
        return json.loads(path.read_text())

    manifest_path = checked_file(manifest_path, manifest_digest)
    manifest = json.loads(manifest_path.read_text())
    protocol = checked_json(manifest['protocol'])
    require(protocol.get('execution_authorized') is True, 'QC protocol must explicitly record execution authorization')
    for path, digest in HELPERS.items():
        checked_file(path, digest)
    require([(c['subject'], c['session']) for c in manifest['cases']] == list(CASES.items()), 'Unexpected participant identities/order')
    output = Path(output).resolve()
    require(output.parent == (BRANCH / 'results').resolve() and not output.exists(), 'Refuse unexpected/existing output directory')
    all_results, all_draw_rows, all_sample_ids, count_rows, metric_rows, area_rows = [], [], {}, [], [], []
    replay_checks = []
    for case in manifest['cases']:
        subject, session = case['subject'], case['session']
        pilot, completion = checked_json(case['original_protocol']), checked_json(case['completion'])
        require((pilot['subject'], pilot['session'], pilot['hemisphere']) == (subject, session, 'right'), 'Protocol identity mismatch')
        require((completion['subject'], completion['session'], completion['status']) == (subject, session, 'COMPLETE_ENDPOINT_FEASIBILITY'), 'Completion identity mismatch')
        require(completion['protocol_sha256'] == case['original_protocol']['sha256'], 'Original protocol/completion mismatch')
        require(pilot['sources'] == {'PP': PP_NAME, 'PT': PT_NAME} and pilot['targets'] == {'MFG': D_NAMES, 'IFG': V_NAMES}, 'Atlas definitions changed')
        require(pilot['variants'] == VARIANTS, 'Original sensitivity variants changed')
        native = {}
        for key in ['native_white', 'native_orig', 'dk_annotation', 'destrieux_annotation']:
            native[key] = checked_file(pilot['input_files'][key]['path'], pilot['input_files'][key]['sha256'])
        vertices, faces = nib.freesurfer.read_geometry(native['native_white'])
        areas = vertex_areas_mm2(vertices, faces)
        dk, _, dk_names = nib.freesurfer.read_annot(native['dk_annotation'])
        dx, _, dx_names = nib.freesurfer.read_annot(native['destrieux_annotation'])
        dk_names, dx_names = [n.decode() for n in dk_names], [n.decode() for n in dx_names]
        require(len(dk) == len(dx) == len(vertices), 'Geometry/annotation vertex mismatch')
        require(len(set(dk_names)) == len(dk_names) and len(set(dx_names)) == len(dx_names), 'Ambiguous atlas labels')
        pp, pt = dx == dx_names.index(PP_NAME), dx == dx_names.index(PT_NAME)
        dk_masks = {name: dk == dk_names.index(name) for name in D_NAMES + V_NAMES}
        dorsal, ventral = np.isin(dk, [dk_names.index(n) for n in D_NAMES]), np.isin(dk, [dk_names.index(n) for n in V_NAMES])
        require(not np.any(dorsal & ventral) and not np.any(pp & pt), 'Overlapping source/target groups')
        posterior, posterior_definition = posterior_half_by_area(vertices, areas, pt, nib.load(native['native_orig']))
        dk_at_vertex = np.asarray([dk_names[i] if i >= 0 else 'unknown' for i in dk], dtype=object)
        footprints = Footprints(graph_from_mesh(vertices, faces), areas, dorsal, ventral, dk_masks)
        pairings, ids_by_radius = {}, {}
        for radius in ['1', '2', '3']:
            pair_path = checked_file(completion['pair_files'][radius], completion['output_sha256'][completion['pair_files'][radius]])
            with np.load(pair_path, allow_pickle=False) as data:
                pairs = {k: data[k] for k in data.files}
            validate_pairings(pairs, float(radius), len(vertices), pp, pt, dorsal | ventral)
            require(np.array_equal(pairs['target_code'], np.where(dorsal[pairs['target_vertex']], 3, 4)), 'Frontal target code/atlas mismatch')
            phases = {'original': {name: np.sort(pairs['streamline_id'][pairs['source_code'] == code]) for name, code in [('PP', 1), ('PT', 2)]}}
            required = PHASES[1:] if radius == '2' else ['anatomical_qc']
            require(list(case['radii'][radius]) == required, 'Unexpected phase set or order for radius ' + radius)
            for phase in required:
                phases[phase] = {}
                for name in ['PP', 'PT']:
                    record = case['radii'][radius][phase][name]
                    path = checked_file(record['path'], record['sha256'])
                    ids = np.load(path, allow_pickle=False)
                    phases[phase][name] = validate_ids(ids, phases['original'][name], phase + '/' + name)
                    if phase.startswith('scilpy'):
                        require(np.isin(ids, phases['anatomical_qc'][name]).all(), 'Shape filtering included anatomically excluded parents')
            if radius == '2':
                for name in ['PP', 'PT']:
                    require(np.isin(phases['scilpy_alpha_0p6'][name], phases['scilpy_alpha_0p4'][name]).all(), 'Higher alpha retained parents absent at lower alpha')
            pairings[radius], ids_by_radius[radius] = pairs, phases
        original_summary_path = Path(case['completion']['path']).parent / 'surface_metrics_summary.json'
        original_summary = checked_json({'path': str(original_summary_path), 'sha256': sha(original_summary_path)})
        results = []
        for variant in VARIANTS:
            radius = str(int(variant['capture_mm']))
            phases = ids_by_radius[radius]
            if variant['id'] != 'primary':
                phases = {name: phases[name] for name in ['original', 'anatomical_qc']}
            result, draws, sampled_ids = compare_variant(
                pairings[radius], phases, footprints, variant, dk_at_vertex,
                posterior_mask=posterior if variant['PT_extent'] == 'posterior_half_area' else None)
            results.append(result)
            all_draw_rows.extend({'subject': subject, 'session': session, **row} for row in draws)
            all_sample_ids.update({subject + '__' + key: value for key, value in sampled_ids.items()})
            old = next(v for v in original_summary['variants'] if v['name'] == variant['id'])
            new = result['phases']['original']['within_phase_matched']
            require(new['status'] == old['status'], 'Original metric replay changed estimability')
            if new['status'] == 'estimable':
                for metric in METRIC_NAMES:
                    for statistic in ['mean', 'median', 'p2_5', 'p97_5']:
                        require(np.isclose(new['metrics'][metric][statistic], old['metrics'][metric][statistic], rtol=0, atol=1e-12),
                                'Original metric replay mismatch: ' + subject + '/' + variant['id'] + '/' + metric)
            replay_checks.append({'subject': subject, 'variant': variant['id'], 'status': 'original_matched_summary_reproduced_at_1e-12'})
            for phase, phase_result in result['phases'].items():
                for source, src in phase_result['descriptive']['sources'].items():
                    count_rows.append({'subject': subject, 'session': session, 'variant': variant['id'], 'phase': phase, 'source': source,
                                       'count': src['unique_original_parent_count'], 'MFG_count': src['MFG_count'], 'IFG_count': src['IFG_count'], **src['DK_parcel_counts']})
                    for region, values in src['regional_areas'].items():
                        area_rows.append({'subject': subject, 'session': session, 'variant': variant['id'], 'phase': phase, 'source': source,
                                          'region': region, 'unique_parent_count': src['unique_original_parent_count'],
                                          'interpretation': 'descriptive_count_dependent', **values})
                for scope, measured in [('within_phase', phase_result['within_phase_matched']), ('common_m', result['common_m_comparison']['phases'][phase])]:
                    row = {'subject': subject, 'session': session, 'variant': variant['id'], 'phase': phase, 'matching_scope': scope,
                           'status': measured['status'], 'matched_n_per_source': measured['matched_streamlines_per_source']}
                    for metric in METRIC_NAMES:
                        for statistic in ['mean', 'p2_5', 'p97_5']:
                            row[f'{metric}_{statistic}'] = measured['metrics'][metric][statistic]
                    metric_rows.append(row)
        all_results.append({'subject': subject, 'session': session, 'independent_participants': 1,
                            'target_area_mm2': {'MFG': float(areas[dorsal].sum()), 'IFG': float(areas[ventral].sum())},
                            'posterior_PT_definition': posterior_definition, 'variants': results})
    require(all(sha(path) == digest for path, digest in checked.items()), 'An input changed during analysis')
    output.mkdir(parents=True)
    count_path, metric_path = output / 'endpoint_parcel_counts.csv', output / 'matched_endpoint_comparison.csv'
    area_path, draw_path, selected_path = output / 'descriptive_surface_areas.csv', output / 'subsampling_draws.csv', output / 'sampled_original_parent_ids.npz'
    write_csv(count_path, count_rows)
    write_csv(metric_path, metric_rows)
    write_csv(area_path, area_rows)
    write_csv(draw_path, all_draw_rows, ['subject', 'session', 'variant', 'phase', 'matching_scope', 'draw', 'matched_streamlines_per_source', *METRIC_NAMES])
    np.savez_compressed(selected_path, **all_sample_ids)
    summary = {
        'status': 'COMPLETE_ENDPOINT_COMPARISON_AFTER_EXPLICIT_QC', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'input_manifest_path': str(manifest_path), 'input_manifest_sha256': manifest_digest,
        'protocol_path': manifest['protocol']['path'], 'protocol_sha256': manifest['protocol']['sha256'],
        'script_sha256': sha(__file__), 'input_sha256': checked,
        'runtime_versions': {name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'nibabel']},
        'cases': all_results, 'original_replay_checks': replay_checks,
        'output_sha256': {str(path): sha(path) for path in [count_path, metric_path, area_path, draw_path, selected_path]},
        'primary_phase': 'anatomical_qc', 'primary_variant': 'primary',
        'scilpy_scope': 'Sensitivity only; alpha0.4 and0.6 applied after anatomicalQC to identical source-specific inputs.',
        'matching_rule': 'Within phase min(PP,PT); comparison across phases uses the same minimum across all phase-by-source pools.',
        'rng_rule': 'Stable original parent ordering; reset default_rng(115) per phase/scope; PP thenPT sampling without replacement.',
        'support_floor': SUPPORT_FLOOR, 'computational_subsampling_repeats': DRAWS,
        'interval_interpretation': '2.5-97.5percentile range over computational subsamples, not a populationCI.',
        'units': {'coverage': 'fraction of target corticalsurfacearea', 'contrast': 'fraction difference; multiply100 for percentagepoints', 'overlap': 'area-weighted Jaccard fraction', 'surface_area': 'mm2'},
        'primary_contrast': '(PT_MFGcoverage-PT_IFGcoverage)-(PP_MFGcoverage-PP_IFGcoverage)',
        'target_name_translation': {'dorsal': 'MFG', 'ventral': 'IFG'},
        'legacy_backend_source_name_translation': {'pitch': 'PP', 'spatial': 'PT'},
        'functional_interpretation': 'Legacy metric names are anatomical proxies; neither functionalwhat/where selectivity nor tractroute identity is established.',
        'raw_descriptives_are_count_dependent': True, 'streamlines_are_independent_subjects': False,
        'population_inference_performed': False, 'original_files_modified': False,
        'endpoint_assignments_changed': False, 'new_tracking_performed': False,
        'anatomical_validity_note': 'Accepted ID lists operationalize the recordedQC rule, not proof of genuine axonal connectivity.',
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({'output': str(output), 'original_replay_checks': len(replay_checks), 'cases': len(all_results)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--output', type=Path, default=BRANCH / 'results/endpoint_comparison')
    args = parser.parse_args()
    run(args.manifest, args.manifest_sha256, args.output)


if __name__ == '__main__':
    main()
