#!/path/to/home/fsl/bin/python3
"""Map targeted-run seeds and terminal endpoints using the existing frozen geometry.

Run IDs are local to one subject/source/repeat; they must never be merged with
original whole-brain parent IDs. The successful seed CSV cannot describe failed
seed attempts. No trajectory is selected by its interior or forced frontal route.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
BRANCH = Path(__file__).resolve().parents[1]
PROJECT = BRANCH.parent
sys.path.insert(0, str(PROJECT / 'scripts'))
import nibabel as nib
import numpy as np
from run_s003_pathway_pilot import (EndpointMapper, annotation_codes, extract_pairs,
                                    read_tck_endpoints, sha256, write_json)

CASES = {'7T_s026': 'SESSION_S026', '7T_s029': 'SESSION_S029', '7T_s030': 'SESSION_S030'}
HELPER_SHA = '60732fd515959acd66da845d9df6f116b3bb57bf6d666253c112e96b263986a2'


def geometry(subject, frozen_plan=None):
    if subject not in CASES:
        raise ValueError('Participant outside the authorized three')
    if sha256(PROJECT / 'scripts/run_s003_pathway_pilot.py') != HELPER_SHA:
        raise ValueError('Endpoint helper changed')
    path = PROJECT / f'results/{subject.removeprefix("7T_")}_pathway_pilot_2026-11-27/frozen_protocol.json'
    if frozen_plan is not None and sha256(path) != frozen_plan['preserved_original_files'][str(path)]:
        raise ValueError('Original geometry protocol differs from pilot frozen record')
    protocol = json.loads(path.read_text())
    if protocol['subject'] != subject or protocol['session'] != CASES[subject]:
        raise ValueError('Subject/session protocol mismatch')
    checked = {str(path): sha256(path)}
    files = protocol['input_files']
    for key in ['native_white', 'destrieux_annotation', 'dk_annotation', 'mapping_qc']:
        item = files[key]
        digest = sha256(item['path'])
        if digest != item['sha256']:
            raise ValueError('Anatomical input changed: ' + key)
        checked[item['path']] = digest
    native, faces = nib.freesurfer.read_geometry(files['native_white']['path'])
    codes = annotation_codes(native, files['destrieux_annotation']['path'], files['dk_annotation']['path'], protocol)
    transform = np.asarray(protocol['source_surface_to_DWI_world'])
    mapping = json.loads(Path(files['mapping_qc']['path']).read_text())
    if not np.array_equal(transform, mapping['matrices']['source_surface_to_DWI_world']):
        raise ValueError('Reviewed transform mismatch')
    world = nib.affines.apply_affine(transform, native)
    mapper = EndpointMapper(world, faces, codes, 3., .25)
    return mapper, checked


def read_seeds(path):
    rows = []
    with Path(path).open(newline='') as stream:
        for row in csv.reader(stream):
            if not row or not any(x.strip() for x in row) or row[0].lstrip().startswith('#'):
                continue
            row = [x.strip() for x in row]
            while row and row[-1] == '':
                row.pop()
            if len(row) != 5:
                raise ValueError('Expected MRtrix seed CSV: ID, seed index, x, y, z')
            rows.append([float(x) for x in row])
    values = np.asarray(rows, dtype=float).reshape(-1, 5)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite seed CSV')
    if not np.array_equal(values[:, 0], values[:, 0].astype(np.int64)):
        raise ValueError('Seed IDs are not integers')
    order = np.argsort(values[:, 0], kind='stable')
    values = values[order]
    if not np.array_equal(values[:, 0], np.arange(len(values))):
        raise ValueError('Seed CSV IDs must be unique and cover every written parent')
    return values


def validate_run(run_directory, subject, source, repeat, seed_test, seeds, tractogram):
    record_path, complete_path = run_directory / 'run.json', run_directory / 'completion.json'
    record, complete = json.loads(record_path.read_text()), json.loads(complete_path.read_text())
    spec = record['spec']
    expected = {'subject': subject, 'session': CASES[subject], 'source_roi': source,
                'repeat': None if seed_test else repeat, 'seed_test': seed_test}
    if any(spec.get(k) != v for k, v in expected.items()):
        raise ValueError('Run identity differs from requested mapping')
    if Path(spec['output_directory']).resolve() != run_directory.resolve():
        raise ValueError('Run directory differs from recorded identity')
    if complete['status'] != 'COMPLETE_VERIFIED_TRACKING_ONLY':
        raise ValueError('Tracking has not passed completion validation')
    plan_path = Path(record['protocol'])
    if plan_path.resolve() != (BRANCH / 'config/protocol.frozen.json').resolve() or sha256(plan_path) != record['protocol_sha256']:
        raise ValueError('Tracking protocol mismatch')
    checked = {str(p): sha256(p) for p in [record_path, complete_path, plan_path]}
    for name, path in [('seeds.csv', seeds), ('tracks.tck', tractogram)]:
        item = complete['validation']['outputs'][name]
        if Path(item['path']).resolve() != path.resolve() or sha256(path) != item['sha256']:
            raise ValueError('Tracking output identity/hash mismatch: ' + name)
        checked[str(path)] = item['sha256']
    return json.loads(plan_path.read_text()), checked, spec, complete


def exact_seed_positions(seed_values, tractogram):
    from run_tracking import read_tck
    header, data, starts, stops = read_tck(tractogram)
    if len(stops) != len(seed_values):
        raise ValueError('Successful seed count differs from parent tractogram count')
    indices = seed_values[:, 1].astype(np.int64)
    if not np.array_equal(indices, seed_values[:, 1]) or np.any(indices < 0) or np.any(indices >= stops - starts):
        raise ValueError('Invalid seed-point index within recorded parent')
    exact = np.asarray(data[starts + indices], dtype=float)
    maximum = float(np.linalg.norm(exact - seed_values[:, 2:5], axis=1).max()) if len(exact) else 0.
    if maximum > .002:
        raise ValueError('Seed CSV coordinate differs from indexed TCK point by more than0.002mm')
    result = seed_values.copy()
    result[:, 2:5] = exact
    return result, maximum


def pack_mapping(maps):
    ids = sorted(maps)
    result = {'flat_id': np.asarray(ids, dtype=np.int64)}
    for key in ['code', 'vertex', 'triangle', 'distance_mm', 'status']:
        dtype = '<U32' if key == 'status' else np.float64 if key == 'distance_mm' else np.int64
        result[key] = np.asarray([maps[i][key] for i in ids], dtype=dtype)
    return result


def classify_seeds(mapper, seeds, source):
    maps = {}
    for i, row in enumerate(seeds):
        maps[i] = mapper.map_point(row[2:5])
        if (i + 1) % 2000 == 0:
            print(f'Mapped {i + 1}/{len(seeds)} successful seeds', flush=True)
    packed = pack_mapping(maps)
    code = {'PP': 1, 'PT': 2}[source]
    valid = (packed['status'] == 'mapped') & (packed['code'] == code) & (packed['distance_mm'] <= 2. + 1e-8)
    labels = Counter()
    for m in maps.values():
        category = m['status']
        if category == 'mapped':
            category = 'outside_2mm' if m['distance_mm'] > 2. + 1e-8 else f'code_{m["code"]}'
        labels[category] += 1
    packed.update(seed_RAS_mm=seeds[:, 2:5], seed_index_within_parent=seeds[:, 1], same_source_within_2mm=valid)
    return packed, valid, dict(labels)


def run(run_directory, subject, source, repeat, output=None, tractogram=None, seeds=None, seed_test=False):
    run_directory = Path(run_directory).resolve()
    output = Path(output) if output else run_directory / ('seed_assignment' if seed_test else 'endpoint_analysis')
    if output.exists():
        raise FileExistsError('Preserving existing output: ' + str(output))
    if not seed_test and repeat not in [1, 2]:
        raise ValueError('Repeat must be 1 or 2')
    seeds = Path(seeds) if seeds else run_directory / 'seeds.csv'
    tractogram = Path(tractogram) if tractogram else run_directory / 'tracks.tck'
    frozen_plan, checked, spec, completion = validate_run(run_directory, subject, source, repeat, seed_test, seeds, tractogram)
    mapper, geometry_checks = geometry(subject, frozen_plan)
    checked.update(geometry_checks)
    seed_values, csv_error = exact_seed_positions(read_seeds(seeds), tractogram)
    seed_maps, seed_valid, seed_categories = classify_seeds(mapper, seed_values, source)
    output.mkdir(parents=True)
    seed_output = output / 'seed_mapping.npz'
    np.savez_compressed(seed_output, **seed_maps)
    summary = {
        'status': 'COMPLETE_SEED_ASSIGNMENT' if seed_test else 'RUNNING',
        'subject': subject, 'session': CASES[subject], 'source': source, 'repeat': repeat,
        'run_directory': str(run_directory), 'script_sha256': sha256(__file__),
        'run_local_id_scope': f'{subject}/{CASES[subject]}/{source}/repeat{repeat}',
        'seed_test_only': seed_test, 'successful_seed_count': len(seed_values),
        'seed_gate': 'Exact nearest pure same-source triangle on whole RH white; <=2mm; reject rivals within nearest+0.25mm.',
        'seed_gate_pass_count': int(seed_valid.sum()), 'seed_gate_fail_count': int((~seed_valid).sum()),
        'seed_categories': seed_categories,
        'seed_coordinate_source': 'Full-precision Float32 point at seed index in exact original run TCK; CSV positions checked within0.002mm.',
        'maximum_seed_csv_rounding_distance_mm': csv_error,
        'attempted_seeds_verified': completion['validation']['attempted_seeds'],
        'run_id': spec['run_id'],
        'seed_observation_limit': 'Seed CSV covers successful written tracks only, not all attempts. SeedTest separately samples the seeding mechanism.',
        'input_sha256': checked, 'output_sha256': {str(seed_output): sha256(seed_output)},
    }
    if not seed_test:
        checked[str(tractogram)] = sha256(tractogram)
        endpoints, _, _, _, info = read_tck_endpoints(tractogram)
        if len(endpoints) != len(seed_values):
            raise ValueError('Successful seed count differs from parent tractogram count')
        flat = endpoints.reshape(-1, 3)
        candidates, prefilter = mapper.source_prefilter(flat)
        maps = {int(i): mapper.map_point(flat[i]) for i in candidates}
        possible = [i for i, m in maps.items() if m['status'] == 'mapped' and m['code'] in [1, 2]]
        for i in possible:
            opposite = 2 * (i // 2) + 1 - (i % 2)
            if opposite not in maps:
                maps[opposite] = mapper.map_point(flat[opposite])
        endpoint_output = output / 'endpoint_mapping.npz'
        np.savez_compressed(endpoint_output, **pack_mapping(maps))
        summary['output_sha256'][str(endpoint_output)] = sha256(endpoint_output)
        summary.update(tractogram=str(tractogram), accepted_tracking_count=len(endpoints),
                       tractogram_info=info, endpoint_prefilter=prefilter, captures={})
        code = {'PP': 1, 'PT': 2}[source]
        for radius in [1, 2, 3]:
            pairs, counts = extract_pairs(endpoints, maps, radius)
            intended_source = pairs['source_code'] == code
            gate = intended_source & seed_valid[pairs['streamline_id']]
            primary_pairs = {k: v[gate] for k, v in pairs.items()}
            target_path = output / f'pairs_capture_{radius}mm.npz'
            np.savez_compressed(target_path, **primary_pairs)
            summary['output_sha256'][str(target_path)] = sha256(target_path)
            auditory_ids = {i // 2 for i, m in maps.items()
                            if m['status'] == 'mapped' and m['code'] == code and m['distance_mm'] <= radius + 1e-8}
            summary['captures'][str(radius)] = {
                'pair_file': str(target_path), 'seed_gate_mm': 2., 'endpoint_capture_mm': radius,
                'all_written_tracks_intended_source_terminal': len(auditory_ids),
                'seed_gate_pass_and_intended_source_terminal': sum(bool(seed_valid[i]) for i in auditory_ids),
                'intended_source_frontal_before_seed_gate': int(intended_source.sum()),
                'intended_source_frontal_rejected_seed_gate': int((intended_source & ~gate).sum()),
                'accepted_same_seed_source_frontal': int(gate.sum()),
                'MFG_count': int(np.sum(primary_pairs['target_code'] == 3)),
                'IFG_count': int(np.sum(primary_pairs['target_code'] == 4)),
                'all_source_counts_before_seed_gate': counts,
            }
        summary['status'] = 'COMPLETE_TARGETED_SEED_AND_ENDPOINT_MAPPING'
    if any(sha256(p) != h for p, h in checked.items()):
        raise ValueError('Input changed during mapping')
    summary['created_utc'] = datetime.now(timezone.utc).isoformat()
    write_json(output / 'mapping_summary.json', summary)
    print(json.dumps({k: summary[k] for k in ['status', 'subject', 'source', 'repeat', 'successful_seed_count', 'seed_gate_pass_count']}), flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run-directory', required=True, type=Path)
    p.add_argument('--subject', required=True, choices=CASES)
    p.add_argument('--source', required=True, choices=['PP', 'PT'])
    p.add_argument('--repeat', type=int, default=0)
    p.add_argument('--output', type=Path)
    p.add_argument('--tractogram', type=Path)
    p.add_argument('--seeds', type=Path)
    p.add_argument('--seed-test', action='store_true')
    a = p.parse_args()
    run(a.run_directory, a.subject, a.source, a.repeat, a.output, a.tractogram, a.seeds, a.seed_test)
