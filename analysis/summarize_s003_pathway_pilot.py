#!/path/to/home/fsl/bin/python3
"""Summarize an explicitly frozen S003 PP/PT pilot, after endpoint extraction.

Graph footprints follow native-white mesh edges, then are clipped to the common
frontal domain. Sampling intervals describe finite-tractogram subsampling only.
This script must not be run on endpoints before protocol freeze/authorization.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import heapq
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import nibabel as nib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from surface_metrics import participant_metrics, vertex_areas_mm2


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/s003_pathway_pilot_2026-11-27'
FROZEN_PROTOCOL_SHA256 = '0ce5f1327ba36d73914b12b70e19f81a8201fef9eb8d6f08bd4394ac0eea76ef'
D_NAMES = ['caudalmiddlefrontal', 'rostralmiddlefrontal']
V_NAMES = ['parsopercularis', 'parstriangularis', 'parsorbitalis']
PP_NAME, PT_NAME = 'G_temp_sup-Plan_polar', 'G_temp_sup-Plan_tempo'
LEGACY_NAMES = {'pitch': 'PP', 'spatial': 'PT'}
METRIC_NAMES = ['PP_dorsal', 'PP_ventral', 'PT_dorsal', 'PT_ventral',
                'PT_minus_PP_dorsal_ventral_contrast', 'area_weighted_Jaccard']


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def graph_from_mesh(vertices, faces):
    """Undirected unique mesh-edge lengths; no duplicate-edge summation."""
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    length = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    require(np.isfinite(length).all() and np.all(length > 0), 'Invalid mesh edge length')
    rows, cols = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    return coo_matrix((np.r_[length, length], (rows, cols)),
                      shape=(len(vertices), len(vertices))).tocsr()


def bounded_graph_distances(graph, start, maximum):
    """Dijkstra restricted to a physical radius, without a dense N-by-N array."""
    require(0 <= start < graph.shape[0] and maximum >= 0, 'Invalid graph query')
    distances = {int(start): 0.0}
    queue = [(0.0, int(start))]
    while queue:
        distance, vertex = heapq.heappop(queue)
        if distance > distances[vertex] or distance > maximum:
            continue
        lo, hi = graph.indptr[vertex:vertex + 2]
        for neighbor, length in zip(graph.indices[lo:hi], graph.data[lo:hi]):
            candidate = distance + float(length)
            if candidate <= maximum + 1e-12 and candidate < distances.get(int(neighbor), np.inf):
                distances[int(neighbor)] = candidate
                heapq.heappush(queue, (candidate, int(neighbor)))
    return distances


def posterior_half_by_area(vertices, areas, pt_mask, orig):
    transform = orig.affine @ np.linalg.inv(orig.header.get_vox2ras_tkr())
    require(np.isfinite(transform).all() and
            np.allclose(np.linalg.svd(transform[:3, :3], compute_uv=False), 1, atol=1e-5),
            'Native surface-to-scanner geometry is not rigid within precision')
    world = nib.affines.apply_affine(transform, vertices)
    ids = np.flatnonzero(pt_mask)
    require(len(ids) > 0 and areas[ids].sum() > 0, 'Empty PT parcel')
    ordered = ids[np.argsort(world[ids, 1], kind='stable')]
    cutoff_index = np.searchsorted(np.cumsum(areas[ordered]), areas[ids].sum() / 2, side='left')
    cutoff = float(world[ordered[cutoff_index], 1])
    posterior = pt_mask & (world[:, 1] <= cutoff)
    return posterior, {'frame': 'orig scanner RAS millimetres',
        'rule': 'Within whole PT, y <= first y reaching half total native barycentric vertex area, including every coordinate tie.',
        'cutoff_y_mm': cutoff, 'surface_to_scanner_RAS': transform.tolist(),
        'posterior_vertex_count': int(posterior.sum()),
        'whole_PT_vertex_count': int(pt_mask.sum()),
        'posterior_white_area_mm2': float(areas[posterior].sum()),
        'whole_PT_white_area_mm2': float(areas[pt_mask].sum()),
        'posterior_area_fraction': float(areas[posterior].sum() / areas[pt_mask].sum()),
        'functional_localization_claim': False}


def translate_backend(metrics):
    """Use the tested legacy backend while exposing anatomical labels only."""
    result = {}
    for old, new in LEGACY_NAMES.items():
        for region in ['dorsal', 'ventral']:
            result[f'{new}_{region}'] = metrics['coverage'][f'{old}_{region}']
    result['PT_minus_PP_dorsal_ventral_contrast'] = metrics['source_by_target_contrast']
    result['area_weighted_Jaccard'] = metrics['pfc_overlap_jaccard']
    return result


def summarize_draws(values):
    a = np.asarray(values, dtype=float)
    require(a.ndim == 1 and len(a) > 0 and np.isfinite(a).all(), 'Invalid computational draws')
    return {'mean': float(a.mean()), 'median': float(np.median(a)),
            'p2_5': float(np.quantile(a, .025)), 'p97_5': float(np.quantile(a, .975)),
            'min': float(a.min()), 'max': float(a.max()),
            'status': 'estimable', 'interval_type': 'computational_subsampling_percentile_range_not_population_CI'}


def measure_variant(pairings, posterior_mask, variant, graph, areas,
                    dorsal, ventral, support_floor=20, draws=200, seed=115):
    """Match full eligible source pools; do not filter a prior matched sample."""
    require(support_floor == 20 and draws == 200 and seed == 115,
            'Unexpected pilot support/sampling settings')
    source = pairings['source_code']
    pp = np.flatnonzero(source == 1)
    pt = np.flatnonzero(source == 2)
    if variant['PT_extent'] == 'posterior_half':
        pt = pt[posterior_mask[pairings['source_vertex'][pt]]]
    else:
        require(variant['PT_extent'] == 'whole', 'Unknown PT extent')
    # Stable parent ID ordering makes draws invariant to file row order.
    pp = pp[np.argsort(pairings['streamline_id'][pp], kind='stable')]
    pt = pt[np.argsort(pairings['streamline_id'][pt], kind='stable')]
    n_pp, n_pt = len(pp), len(pt)
    m = min(n_pp, n_pt)
    result = {**variant, 'retained_unique_parent_streamlines': {'PP': n_pp, 'PT': n_pt},
              'matched_streamlines_per_source': m, 'draws_planned': draws, 'random_seed': seed,
              'support_floor_unique_streamlines_per_source': support_floor,
              'support_floor_is_pragmatic_not_validated': True,
              'smaller_pool_fully_included_in_every_draw': True}
    if m < support_floor:
        result.update(status='non_estimable', draws_performed=0,
                      reason='At least one source has fewer than 20 unique retained source-to-frontal parent streamlines.',
                      metrics={k: {'status': 'non_estimable', 'mean': None, 'median': None,
                                   'p2_5': None, 'p97_5': None, 'reason': 'insufficient_reconstruction_support'}
                               for k in METRIC_NAMES})
        return result, []

    domain = dorsal | ventral
    domain_ids = np.flatnonzero(domain)
    domain_lookup = np.full(len(areas), -1, dtype=np.int32)
    domain_lookup[domain_ids] = np.arange(len(domain_ids))
    radius = float(variant['footprint_radius_mm'])
    neighborhoods = {}
    for vertex in np.unique(pairings['target_vertex'][np.r_[pp, pt]]):
        # Traverse full right-white mesh, then clip occupied vertices to PFC.
        all_neighbors = np.fromiter(bounded_graph_distances(graph, int(vertex), radius), dtype=np.int32)
        neighborhoods[int(vertex)] = domain_lookup[all_neighbors[domain[all_neighbors]]]
    local_areas, local_d, local_v = areas[domain], dorsal[domain], ventral[domain]
    local_domain = np.ones(len(domain_ids), dtype=bool)

    def footprint(rows):
        mask = np.zeros(len(domain_ids), dtype=bool)
        for vertex in np.unique(pairings['target_vertex'][rows]):
            mask[neighborhoods[int(vertex)]] = True
        return mask

    rng = np.random.default_rng(seed)
    draw_rows = []
    for draw in range(draws):
        chosen_pp = pp if n_pp == m else pp[rng.choice(n_pp, m, replace=False)]
        chosen_pt = pt if n_pt == m else pt[rng.choice(n_pt, m, replace=False)]
        measured = translate_backend(participant_metrics(
            local_areas, footprint(chosen_pp), footprint(chosen_pt), local_d, local_v, local_domain,
            pitch_reconstruction_valid=True, spatial_reconstruction_valid=True))
        require(all(x['status'] == 'estimable' for x in measured.values()),
                'Supported source pool yielded an invalid/empty cortical footprint')
        draw_rows.append({'variant': variant['name'], 'draw': draw,
                          'matched_streamlines_per_source': m,
                          **{k: x['value'] for k, x in measured.items()}})
    result.update(status='estimable', draws_performed=draws,
                  metrics={k: summarize_draws([row[k] for row in draw_rows]) for k in METRIC_NAMES},
                  intervals_collapse_when_source_pool_counts_match=bool(n_pp == n_pt))
    return result, draw_rows


def validate_pairings(data, capture, vertex_count, pp_mask, pt_mask, domain):
    needed = ['streamline_id', 'source_code', 'source_vertex', 'target_vertex',
              'source_distance_mm', 'target_distance_mm']
    require(all(k in data for k in needed), 'Missing endpoint pairing arrays')
    n = len(data['streamline_id'])
    require(all(data[k].shape == (n,) for k in needed), 'Pairing array dimensions differ')
    for key in ['streamline_id', 'source_code', 'source_vertex', 'target_vertex']:
        require(np.issubdtype(data[key].dtype, np.integer), 'Noninteger pairing IDs')
    require(len(np.unique(data['streamline_id'])) == n, 'Repeated parent streamline IDs')
    require(np.isin(data['source_code'], [1, 2]).all(), 'Unexpected source codes')
    for key in ['source_vertex', 'target_vertex']:
        require(np.all((data[key] >= 0) & (data[key] < vertex_count)), 'Invalid surface vertex ID')
    require(pp_mask[data['source_vertex'][data['source_code'] == 1]].all() and
            pt_mask[data['source_vertex'][data['source_code'] == 2]].all(), 'Source IDs disagree with atlas')
    require(domain[data['target_vertex']].all(), 'Target vertex outside common frontal domain')
    for key in ['source_distance_mm', 'target_distance_mm']:
        require(np.isfinite(data[key]).all() and np.all(data[key] >= 0) and
                np.all(data[key] <= capture + 1e-5), 'Invalid/excessive endpoint capture distance')


def write_csv(path, rows, fieldnames):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_figures(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'savefig.dpi': 170})
    primary = next(x for x in results if x['is_primary'])
    figures = []
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout='constrained')
    counts = primary['retained_unique_parent_streamlines']
    ax.bar(['Planum polare (PP)', 'Planum temporale (PT)'], [counts['PP'], counts['PT']],
           color=['#008da6', '#d96b1d'], width=.55)
    ax.axhline(20, color='#666666', linestyle='--', linewidth=1,
               label='Exploratory support floor: 20 per source')
    for i, k in enumerate(['PP', 'PT']):
        ax.text(i, counts[k], str(counts[k]), ha='center', va='bottom')
    ax.set(ylabel='Unique retained parent streamlines',
           title='S003: reconstruction support at 2-mm endpoint capture')
    ax.legend(frameon=False, loc='upper right')
    fig.text(.01, -.04, 'Counts describe tractography yield, not biological connection strength.', fontsize=9)
    for ext in ['pdf', 'png']:
        p = OUT / f'reconstruction_support.{ext}'; fig.savefig(p, bbox_inches='tight'); figures.append(str(p))
    plt.close(fig)
    if primary['status'] == 'estimable':
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained',
                                 gridspec_kw={'width_ratios': [1.8, 1]})
        for j, (source, color) in enumerate([('PP', '#008da6'), ('PT', '#d96b1d')]):
            stats = [primary['metrics'][f'{source}_{region}'] for region in ['dorsal', 'ventral']]
            mean = np.array([x['mean'] for x in stats]) * 100
            low = np.array([x['p2_5'] for x in stats]) * 100
            high = np.array([x['p97_5'] for x in stats]) * 100
            x = np.arange(2) + (j-.5)*.32
            axes[0].bar(x, mean, .30, label=source, color=color)
            # Percentile ranges need not surround the mean; draw endpoints directly.
            axes[0].vlines(x, low, high, color='#222222', linewidth=1.2)
            axes[0].scatter(x, mean, color='#222222', s=9, zorder=3)
        axes[0].set_xticks([0, 1], ['Middle frontal\n(dorsal proxy)', 'Inferior frontal\n(ventral proxy)'])
        axes[0].set_ylabel('Target cortical surface covered (%)')
        axes[0].legend(frameon=False)
        st = primary['metrics']['PT_minus_PP_dorsal_ventral_contrast']
        axes[1].axhline(0, color='#777777', linewidth=1)
        axes[1].vlines(0, st['p2_5']*100, st['p97_5']*100, color='#4b3c78', linewidth=2)
        axes[1].scatter([0], [st['mean']*100], color='#4b3c78', s=50)
        axes[1].set_xticks([0], ['(PT D−V) − (PP D−V)'])
        axes[1].set_ylabel('Coverage difference (percentage points)')
        axes[1].set_xlim(-.7, .7)
        fig.suptitle(f"S003: matched PP–PT endpoint footprints (m = {primary['matched_streamlines_per_source']} each)")
        fig.text(.01, -.07, '200 fixed-seed subsamples; bars/points = means, lines = 2.5–97.5 percentiles.\n'
                 'These ranges describe computational subsampling, not population confidence intervals.\n'
                 'One participant; anatomical parcels do not establish auditory what/where selectivity.', fontsize=9)
        for ext in ['pdf', 'png']:
            p = OUT/f'primary_surface_coverage.{ext}'; fig.savefig(p, bbox_inches='tight'); figures.append(str(p))
        plt.close(fig)
    eligible = [r for r in results if r['status'] == 'estimable']
    if eligible:
        fig, ax = plt.subplots(figsize=(8.5, 4.8), layout='constrained')
        labels = []
        for y, result in enumerate(results):
            labels.append(result['name'])
            if result['status'] == 'estimable':
                st = result['metrics']['PT_minus_PP_dorsal_ventral_contrast']
                ax.hlines(y, st['p2_5'] * 100, st['p97_5'] * 100, color='#4b3c78', linewidth=2)
                ax.scatter(st['mean'] * 100, y, color='#4b3c78', s=35)
            else:
                ax.text(.98, y, 'Not estimable: support <20', va='center', ha='right',
                        transform=ax.get_yaxis_transform(), color='#666666', fontsize=9)
        ax.axvline(0, color='#777777', linewidth=1)
        ax.set_yticks(np.arange(len(results)), labels)
        ax.invert_yaxis()
        ax.set(xlabel='(PT MFG−IFG) − (PP MFG−IFG) coverage (percentage points)',
               title='S003: all prespecified pilot variants')
        fig.text(.01, -.05, 'Points = means; lines = computational 2.5–97.5 percentile ranges.\n'
                 'These are not population confidence intervals; sensitivity results do not replace the primary.', fontsize=9)
        for ext in ['pdf', 'png']:
            p = OUT/f'prespecified_sensitivities.{ext}'; fig.savefig(p, bbox_inches='tight'); figures.append(str(p))
        plt.close(fig)
    return figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--endpoint-report', required=True, type=Path)
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    completion_path = args.endpoint_report.resolve()
    require(sha(protocol_path) == FROZEN_PROTOCOL_SHA256, 'Protocol differs from frozen authorized version')
    protocol = json.loads(protocol_path.read_text())
    require(protocol['status'] == 'frozen_before_endpoint_inspection' and
            protocol['execution_authorized'] is True and protocol['ready_for_execution'] is True and
            protocol['endpoint_data_inspected_before_freeze'] is False,
            'Pilot not frozen/authorized before endpoint inspection')
    require((protocol['subject'], protocol['session'], protocol['hemisphere']) ==
            ('7T_s003', 'SESSION_S003', 'right'), 'Wrong participant/session/hemisphere')
    require(protocol['targets'] == {'MFG': D_NAMES, 'IFG': V_NAMES} and
            protocol['sources'] == {'PP': PP_NAME, 'PT': PT_NAME}, 'Unsupported source/target definitions')
    sampling = protocol['sampling']
    require((sampling['repeats'], sampling['random_seed'], sampling['minimum_unique_streamlines_per_source']) ==
            (200, 115, 20), 'Changed support/sampling settings')
    require(protocol['posterior_PT']['fraction'] == .5, 'Unexpected posterior PT extent')
    require(completion_path == OUT/'completion.json', 'Unexpected endpoint completion location')
    require(completion_path.is_file(), 'Endpoint extraction is not complete')
    completion_sha = sha(completion_path)
    completion = json.loads(completion_path.read_text())
    require(completion['status'] == 'COMPLETE_ENDPOINT_FEASIBILITY' and
            completion['protocol_sha256'] == FROZEN_PROTOCOL_SHA256,
            'Endpoint extraction incomplete or used different protocol')
    for key, value in [('subject', '7T_s003'), ('session', 'SESSION_S003')]:
        if key in completion:
            require(completion[key] == value, 'Endpoint completion identity mismatch')
    summary_path = OUT/'surface_metrics_summary.json'
    require(not summary_path.exists(), 'Existing metrics summary: refuse overwrite')

    files = protocol['input_files']
    checked_inputs = {}
    # The extractor owns verification/read of the large tractogram. This script
    # only reads its hash-pinned pairing outputs, never the tractogram itself.
    for key, entry in files.items():
        if key == 'tractogram':
            continue
        require(sha(entry['path']) == entry['sha256'], 'Changed geometry/provenance input: ' + key)
        checked_inputs[entry['path']] = entry['sha256']
    vertices, faces = nib.freesurfer.read_geometry(files['native_white']['path'])
    areas = vertex_areas_mm2(vertices, faces)
    orig = nib.load(files['native_orig']['path'])
    dx, _, dxn = nib.freesurfer.read_annot(files['destrieux_annotation']['path'])
    dk, _, dkn = nib.freesurfer.read_annot(files['dk_annotation']['path'])
    dxn, dkn = [x.decode() for x in dxn], [x.decode() for x in dkn]
    require(len(dx) == len(dk) == len(vertices), 'Annotations differ from native mesh vertex count')
    require(len(dxn) == len(set(dxn)) and len(dkn) == len(set(dkn)), 'Ambiguous atlas names')
    pp_mask, pt_mask = dx == dxn.index(PP_NAME), dx == dxn.index(PT_NAME)
    dorsal = np.isin(dk, [dkn.index(name) for name in D_NAMES])
    ventral = np.isin(dk, [dkn.index(name) for name in V_NAMES])
    domain = dorsal | ventral
    require(not np.any(dorsal & ventral) and not np.any(pp_mask & pt_mask), 'Overlapping atlas source/target labels')
    require(all(areas[m].sum() > 0 for m in [pp_mask, pt_mask, dorsal, ventral]), 'Empty source/target area')
    posterior, posterior_info = posterior_half_by_area(vertices, areas, pt_mask, orig)
    graph = graph_from_mesh(vertices, faces)
    posterior_ids = np.flatnonzero(posterior)
    posterior_info['connected_components_mesh_induced_subgraph'] = int(
        connected_components(graph[posterior_ids][:, posterior_ids], directed=False, return_labels=False))

    pairings = {}
    for radius in [1, 2, 3]:
        path = OUT/f'pairs_r{radius}mm.npz'
        require(str(path) in completion['output_sha256'], 'Pairing output absent from completion manifest')
        expected = completion['output_sha256'][str(path)]
        require(sha(path) == expected, 'Pairing output hash differs from completed extraction')
        checked_inputs[str(path)] = expected
        with np.load(path, allow_pickle=False) as z:
            arrays = {key: z[key] for key in z.files}
        validate_pairings(arrays, radius, len(vertices), pp_mask, pt_mask, domain)
        if 'target_code' in arrays:
            require(np.array_equal(arrays['target_code'],
                    np.where(dorsal[arrays['target_vertex']], 3, 4)), 'Target codes disagree with atlas anchors')
        for prefix in ['source', 'target']:
            if f'{prefix}_triangle' in arrays:
                face_ids, anchor_ids = arrays[f'{prefix}_triangle'], arrays[f'{prefix}_vertex']
                require(np.issubdtype(face_ids.dtype, np.integer) and
                        np.all((face_ids >= 0) & (face_ids < len(faces))), 'Invalid pairing triangle indices')
                require(np.any(faces[face_ids] == anchor_ids[:, None], axis=1).all(),
                        'Footprint/source anchor is not a corner of assigned triangle')
        pairings[radius] = arrays

    results, all_draws = [], []
    for variant in protocol['variants']:
        extent = {'whole': 'whole', 'posterior_half_area': 'posterior_half'}[variant['PT_extent']]
        normalized = {'name': variant['id'], 'is_primary': variant['id'] == 'primary',
                      'capture_radius_mm': float(variant['capture_mm']),
                      'footprint_radius_mm': float(variant['footprint_mm']), 'PT_extent': extent}
        result, draw_rows = measure_variant(pairings[variant['capture_mm']], posterior, normalized,
            graph, areas, dorsal, ventral, support_floor=20, draws=200, seed=115)
        if result['status'] == 'estimable':
            contrasts = np.asarray([x['PT_minus_PP_dorsal_ventral_contrast'] for x in draw_rows])
            result['computational_contrast_direction'] = {
                'positive_fraction': float(np.mean(contrasts > 0)),
                'zero_fraction': float(np.mean(contrasts == 0)),
                'negative_fraction': float(np.mean(contrasts < 0)),
                'interpretation': 'Descriptive subsampling stability, not a probability of a biological hypothesis.'}
        results.append(result)
        all_draws.extend(draw_rows)
    require(sum(x['is_primary'] for x in results) == 1 and len(results) == 6,
            'Expected exactly one primary and five prespecified sensitivities')

    summary_rows = []
    for result in results:
        for name in METRIC_NAMES:
            stats = result['metrics'][name]
            summary_rows.append({'variant': result['name'], 'capture_mm': result['capture_radius_mm'],
                'footprint_mm': result['footprint_radius_mm'], 'PT_extent': result['PT_extent'],
                'n_PP': result['retained_unique_parent_streamlines']['PP'],
                'n_PT': result['retained_unique_parent_streamlines']['PT'],
                'matched_n_per_source': result['matched_streamlines_per_source'],
                'metric': name, 'status': stats['status'], 'mean': stats['mean'],
                'p2_5': stats['p2_5'], 'p97_5': stats['p97_5'],
                'units': 'fraction_difference' if 'contrast' in name else 'fraction'})
    summary_csv, draws_csv = OUT/'surface_metrics.csv', OUT/'matched_subsampling_draws.csv'
    write_csv(summary_csv, summary_rows, list(summary_rows[0]))
    write_csv(draws_csv, all_draws, ['variant', 'draw', 'matched_streamlines_per_source', *METRIC_NAMES])
    figures = make_figures(results)
    require(sha(protocol_path) == FROZEN_PROTOCOL_SHA256 and sha(completion_path) == completion_sha,
            'Protocol/completion changed during summary')
    require(all(sha(path) == h for path, h in checked_inputs.items()), 'Input changed during summary')
    output_paths = [summary_csv, draws_csv, *map(Path, figures)]
    primary = next(x for x in results if x['is_primary'])
    report = {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'subject': '7T_s003', 'session': 'SESSION_S003',
        'status': ('FEASIBILITY_ONLY_INSUFFICIENT_SUPPORT_ROUTE_REVIEW_PENDING'
                   if all(r['status'] == 'non_estimable' for r in results)
                   else 'COMPUTED_PILOT_METRICS_ROUTE_VISUAL_REVIEW_PENDING'),
        'primary_quantitative_status': primary['status'],
        'independent_participants': 1,
        'protocol_path': str(protocol_path), 'protocol_sha256': FROZEN_PROTOCOL_SHA256,
        'endpoint_completion_path': str(completion_path), 'endpoint_completion_sha256': completion_sha,
        'input_sha256': checked_inputs,
        'code_sha256': {str(Path(__file__).resolve()): sha(__file__),
                        str(Path(__file__).parent/'surface_metrics.py'): sha(Path(__file__).parent/'surface_metrics.py')},
        'output_sha256': {str(path): sha(path) for path in output_paths},
        'backend_source_name_translation': {'pitch': 'anatomical PP', 'spatial': 'anatomical PT'},
        'target_name_translation': {'dorsal': 'MFG: caudal and rostral middle frontal',
                                    'ventral': 'IFG: pars opercularis, triangularis, orbitalis'},
        'source_area_mm2': {'PP': float(areas[pp_mask].sum()), 'whole_PT': float(areas[pt_mask].sum()),
                            'posterior_PT': float(areas[posterior].sum())},
        'target_area_mm2': {'MFG': float(areas[dorsal].sum()), 'IFG': float(areas[ventral].sum()),
                            'common_MFG_IFG': float(areas[domain].sum())},
        'posterior_PT_operational_definition': posterior_info,
        'extractor_per_capture_counts': completion.get('per_capture_counts'),
        'variants': results,
        'metrics_units': 'Coverage/Jaccard fractions; contrast fraction difference. Figures multiply coverage/contrast by100 for percent/percentage points.',
        'sampling_interval_interpretation': 'Computational finite-tractogram subsampling variability only, not population confidence intervals. The smaller pool is always entirely used; equal pool sizes yield no sampling variability.',
        'support_floor': '20 unique retained parent streamlines per source, fixed prospectively as a pragmatic reporting floor, not a power or validation threshold.',
        'footprint_interpretation': 'Union of native mesh vertices within specified weighted-edge graph radius; clipped to common MFG/IFG domain. This is an analysis footprint, not axonal terminal area.',
        'reconstruction_valid_backend_flag_basis': 'Hash-verified reviewed source geometry, frozen endpoint rules, nonempty paired cortical footprints and support floor. Does not substitute for pending route visual review.',
        'track_counts_interpretation': 'Computational reconstruction support, not connection strength, axon counts or functional selectivity.',
        'route_visual_review_performed': False, 'population_inference_performed': False,
        'tracking_or_registration_rerun': False, 'original_files_modified': False,
        'scientific_scope': 'One-participant anatomical PP–PT endpoint-distribution pilot; does not identify or validate individual auditory what/where pathways.',
    }
    summary_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(report['status'])
    for r in results:
        counts = r['retained_unique_parent_streamlines']
        print(r['name'], r['status'], f"PP={counts['PP']} PT={counts['PT']} matched={r['matched_streamlines_per_source']}")
        if r['status'] == 'estimable':
            st = r['metrics']['PT_minus_PP_dorsal_ventral_contrast']
            print(f"  contrast={st['mean']*100:.5f} pp; computational percentiles [{st['p2_5']*100:.5f}, {st['p97_5']*100:.5f}]")
    print('Summary:', summary_path)


if __name__ == '__main__':
    main()
