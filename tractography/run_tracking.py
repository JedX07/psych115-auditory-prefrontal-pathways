#!/usr/bin/env python3
"""Isolated fixed-budget native MRtrix expanded run. Default is a dry plan, not execution.

Run with the project FSL Python (numpy/nibabel). Existing output directories are
never overwritten. Completed runs are revalidated and skipped on resume.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import nibabel as nib

BRANCH = Path(__file__).resolve().parents[1]
PROJECT = BRANCH.parent
INVENTORY = PROJECT / 'scilpy_2026-11-27/provenance/active_three_tracking_input_inventory.json'
PROTOCOL = BRANCH / 'config/protocol.frozen.json'
TCKGEN = Path('/usr/local/bin/tckgen')
SUBJECTS = ('7T_s026', '7T_s029', '7T_s030')
SOURCES = ('PP', 'PT')
ATTEMPTS = 250000
SEED_TEST_PLACEMENTS = 2000


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_new(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def read_tck(path):
    header = {}
    with Path(path).open('rb') as f:
        if f.readline().strip() != b'mrtrix tracks':
            raise ValueError('Not a TCK')
        for _ in range(1000):
            line = f.readline()
            if line.strip() == b'END':
                break
            if not line:
                raise ValueError('Incomplete TCK header')
            k, v = line.decode('utf-8').rstrip('\n').split(':', 1)
            header[k] = v.strip()
        else:
            raise ValueError('Overlong TCK header')
    if header['datatype'] != 'Float32LE':
        raise ValueError('Expected native Float32LE')
    loc, offset = header['file'].rsplit(' ', 1)
    if loc != '.':
        raise ValueError('Expected inline TCK')
    offset = int(offset)
    if (Path(path).stat().st_size-offset) % 12:
        raise ValueError('Truncated TCK payload')
    data = np.memmap(path, dtype='<f4', mode='r', offset=offset).reshape(-1, 3)
    nan = np.all(np.isnan(data), axis=1)
    finite = np.all(np.isfinite(data), axis=1)
    inf = np.all(np.isposinf(data), axis=1)
    if not (len(data) > 0 and inf[-1] and inf.sum() == 1 and np.all(nan | finite | inf)):
        raise ValueError('Bad TCK separators or non-finite coordinates')
    stops = np.flatnonzero(nan)
    starts = np.r_[0, stops[:-1]+1]
    if len(stops) and (np.any(stops <= starts) or stops[-1] != len(data)-2):
        raise ValueError('Empty or malformed TCK streamline')
    if int(header['count']) != len(stops):
        raise ValueError('TCK count mismatch')
    return header, data, starts, stops


def validate_outputs(out, spec):
    text = (out/'tracking.log').read_text(errors='replace')
    matches = re.findall(r'(\d+)\s+seeds,\s+(\d+)\s+streamlines,\s+(\d+)\s+selected', text)
    if not matches:
        raise ValueError('No final attempted-seed counter in tracking log')
    attempted, generated, selected = map(int, matches[-1])
    if attempted != spec['requested_attempts']:
        raise ValueError(f'Attempt budget mismatch: {attempted}')
    h, data, starts, stops = read_tck(out/'tracks.tck')
    if selected != len(stops) or generated != int(h['total_count']):
        raise ValueError('Log/TCK generated or selected count mismatch')
    if not 0 <= selected <= generated <= attempted:
        raise ValueError('Invalid tracking funnel counts')
    if int(h['max_num_seeds']) != attempted or int(h['max_num_tracks']) != 0:
        raise ValueError('TCK fixed-budget configuration mismatch')
    if h['mrtrix_version'] != '3.0.8':
        raise ValueError('Unexpected MRtrix version')
    if h['act'] != spec['inputs']['five_tt']['path']:
        raise ValueError('ACT branch mismatch')
    if h['source'] != spec['inputs']['source']['path']:
        raise ValueError('Source image mismatch')
    checked = {}
    if not spec['seed_test']:
        if h['method'] != 'iFOD2':
            raise ValueError('Tracking algorithm mismatch')
        expected = dict(backtrack=1, downsample_factor=3, fod_power=.25,
                        init_threshold=.05, lmax=8, max_angle=45, max_dist=250,
                        max_seed_attempts=1000, max_trials=1000, min_dist=5,
                        rk4=0, samples_per_step=4, sh_precomputed=1,
                        step_size=.45, stop_on_all_include=0, threshold=.05,
                        unidirectional=0)
        for key, value in expected.items():
            if not np.isclose(float(h[key]), value, rtol=0, atol=1e-6):
                raise ValueError(f'Header {key}: {h[key]} != {value}')
            checked[key] = float(h[key])
    else:
        if not np.all(stops-starts == 1):
            raise ValueError('SeedTest should produce one-point streamlines')
    rows = []
    with (out/'seeds.csv').open() as f:
        for row in csv.reader(line for line in f if line.strip() and not line.startswith('#')):
            if len(row) != 6 or row[-1] != '':
                raise ValueError('Unexpected MRtrix seed CSV format')
            rows.append([float(x) for x in row[:5]])
    seed_data = np.asarray(rows, dtype=float).reshape(-1, 5)
    if len(seed_data) != selected:
        raise ValueError('Successful seed record count mismatch')
    if not np.all(np.isfinite(seed_data)):
        raise ValueError('Nonfinite successful seed record')
    if selected:
        if not np.array_equal(seed_data[:, 0], np.arange(selected)):
            raise ValueError('Successful seed record IDs are not run-local TCK order')
        seed_index = seed_data[:, 1].astype(int)
        if not np.array_equal(seed_index, seed_data[:, 1]) or np.any(seed_index < 0) or np.any(seed_index >= stops-starts):
            raise ValueError('Invalid seed point index')
        # CSV uses MRtrix formatted decimal strings; allow 0.002 mm rounding.
        if not np.allclose(data[starts+seed_index], seed_data[:, 2:5], rtol=0, atol=.002):
            raise ValueError('Successful seed coordinates disagree with parent track')
    return dict(attempted_seeds=attempted, generated_streamlines=generated,
                accepted_streamlines=selected, successful_seed_records=selected,
                header=h, tracking_parameters_checked=checked,
                counter_interpretation='Attempted seeds are the final tckgen log counter; total_count is generated tracks, not all attempted seeds. GMWMI internal rejection/optimization retries are not counted in the seed-attempt budget.',
                seed_coordinate_interpretation='Only successful streamline seed coordinates are output; failed initialization positions and pre-optimization candidate positions are unavailable.',
                outputs={name:dict(path=str(out/name),sha256=sha(out/name),bytes=(out/name).stat().st_size) for name in ('tracks.tck','seeds.csv','tracking.log')})


def cases():
    return {x['subject']:x for x in json.loads(INVENTORY.read_text())['cases']}


def make_spec(case, source, repeat, seed_test):
    subject = case['subject']
    folder = BRANCH / ('seed_tests' if seed_test else 'runs') / subject / source
    if not seed_test:
        folder /= f'repeat{repeat}'
    inputs = {k:dict(path=case['local_inputs'][k]['path'],sha256=case['local_inputs'][k]['sha256']) for k in ('reference','five_tt','gmwmi')}
    fod = case['missing_local_inputs']['wm_fod']
    inputs['source'] = inputs['reference'].copy() if seed_test else dict(path=fod['proposed_local_destination'],sha256=fod['expected_sha256'])
    mask = BRANCH/'seed_regions'/subject/f'{source}_gmwmi_continuous.nii.gz'
    inputs['seed_region'] = dict(path=str(mask), sha256=sha(mask) if mask.exists() else None)
    rng_seed = (115_000_000 if seed_test else 315_000_000) + int(subject[-3:])*1000 + (1 if source=='PP' else 2)*100 + (0 if seed_test else repeat)
    n = SEED_TEST_PLACEMENTS if seed_test else ATTEMPTS
    cmd = [str(TCKGEN), inputs['source']['path'], str(folder/'tracks.tck'),
           '-algorithm', 'SeedTest' if seed_test else 'iFOD2',
           '-act', inputs['five_tt']['path'], '-seed_gmwmi', str(mask),
           '-seeds', str(n), '-select', '0', '-nthreads', '0',
           '-output_seeds', str(folder/'seeds.csv'), '-info']
    if seed_test:
        cmd += ['-minlength', '0']
    else:
        cmd += ['-backtrack','-minlength','5','-maxlength','250',
                '-step','0.45','-angle','45','-samples','4','-downsample','3','-power','0.25']
    return dict(run_id=f'{subject}_{case["session"]}_{source}_'+('seedtest' if seed_test else f'repeat{repeat}'),
                subject=subject, session=case['session'], source_roi=source,
                repeat=None if seed_test else repeat, seed_test=seed_test,
                requested_attempts=n, output_directory=str(folder), inputs=inputs,
                command=cmd, environment_overrides={'MRTRIX_RNG_SEED':str(rng_seed)},
                seed_csv_columns=['run_local_streamline_index','seed_point_index','DWI_RAS_x_mm','DWI_RAS_y_mm','DWI_RAS_z_mm'],
                lineage_rule='Streamline IDs are local to this run_id; never join to another repeat or original whole-brain parent IDs.')


def check_inputs(spec, cache):
    for key, item in spec['inputs'].items():
        p = Path(item['path'])
        if not p.is_file() or item['sha256'] is None:
            raise ValueError(f'Missing input {key}: {p}')
        if str(p) not in cache:
            cache[str(p)] = sha(p)
        if cache[str(p)] != item['sha256']:
            raise ValueError(f'Input changed: {p}')
    ref = nib.load(spec['inputs']['reference']['path'])
    seed = nib.load(spec['inputs']['seed_region']['path'])
    if seed.shape != ref.shape or not np.allclose(seed.affine,ref.affine,rtol=0,atol=1e-4):
        raise ValueError('Seed/reference grid mismatch')
    a = np.asarray(seed.dataobj)
    if not np.all(np.isfinite(a)) or a.min() < 0 or a.max() <= 0 or a.max() > 1:
        raise ValueError('Invalid continuous seed region')
    if not np.any((a>0)&(a<1)):
        raise ValueError('Seed region appears binary; continuous GMWMI required')
    original = np.asarray(nib.load(spec['inputs']['gmwmi']['path']).dataobj)
    if not np.array_equal(a[a>0],original[a>0]):
        raise ValueError('Seed region does not preserve original continuous GMWMI values')


def execute(spec, protocol_hash, cache, recover_existing=False):
    check_inputs(spec,cache)
    out = Path(spec['output_directory'])
    complete = out/'completion.json'
    if complete.exists():
        old = json.loads((out/'run.json').read_text())
        if old['spec'] != spec or old['protocol_sha256'] != protocol_hash:
            raise ValueError('Existing completed run uses a different plan')
        fresh = validate_outputs(out,spec)
        recorded = json.loads(complete.read_text())
        if fresh['outputs'] != recorded['validation']['outputs']:
            raise ValueError('Completed outputs changed since validation')
        print(json.dumps({'status':'verified_completed_run_skipped','run_id':spec['run_id']}),flush=True)
        return
    if out.exists() and any(out.iterdir()):
        if recover_existing:
            old = json.loads((out/'run.json').read_text())
            if old['spec'] != spec or old['protocol_sha256'] != protocol_hash:
                raise ValueError('Existing run to recover uses a different plan')
            if (out/'failure.json').exists():
                raise ValueError('Cannot recover a process that returned failure')
            validation = validate_outputs(out,spec)
            write_new(complete,dict(status='COMPLETE_VERIFIED_TRACKING_ONLY',completed_utc=now(),
                                   elapsed_seconds=None,validation=validation,
                                   recovered_existing_outputs_without_rerun=True,
                                   validation_runner_sha256=sha(__file__),
                                   recovery_reason='Initial strict magic-line parser rejected valid MRtrix trailing spaces; completed outputs validated in place without modifying them.',
                                   scope='Tracking integrity only; anatomical seed/endpoint/route and repeatability assessment separate.'))
            print(json.dumps({'status':'recovered_complete_outputs_without_rerun','run_id':spec['run_id'],**{k:validation[k] for k in ('attempted_seeds','generated_streamlines','accepted_streamlines')}}),flush=True)
            return
        raise ValueError(f'Incomplete or unrecognized output preserved; inspect manually: {out}')
    out.mkdir(parents=True,exist_ok=True)
    write_new(out/'run.json',dict(started_utc=now(),protocol=str(PROTOCOL),protocol_sha256=protocol_hash,
                                runner_sha256=sha(__file__),inventory_sha256=sha(INVENTORY),
                                tckgen_realpath=str(TCKGEN.resolve()),tckgen_sha256=sha(TCKGEN),spec=spec))
    env = os.environ.copy()
    env.update(spec['environment_overrides'])
    env.pop('MRTRIX_QUIET',None)
    print(json.dumps({'status':'starting','run_id':spec['run_id'],'requested_attempts':spec['requested_attempts']}),flush=True)
    start = time.monotonic()
    with (out/'tracking.log').open('xb') as log:
        proc = subprocess.run(spec['command'],stdout=log,stderr=subprocess.STDOUT,env=env,check=False)
    if proc.returncode != 0:
        write_new(out/'failure.json',dict(utc=now(),returncode=proc.returncode,elapsed_seconds=time.monotonic()-start))
        raise RuntimeError(f'Tracking failed; originals and partial output preserved: {out}')
    validation = validate_outputs(out,spec)
    write_new(complete,dict(status='COMPLETE_VERIFIED_TRACKING_ONLY',completed_utc=now(),
                           elapsed_seconds=time.monotonic()-start,validation=validation,
                           scope='Tracking integrity only; anatomical seed/endpoint/route and repeatability assessment separate.'))
    print(json.dumps({'status':'completed','run_id':spec['run_id'],**{k:validation[k] for k in ('attempted_seeds','generated_streamlines','accepted_streamlines')}}),flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',action='store_true',help='Execute, otherwise print the planned run specs.')
    ap.add_argument('--seed-test',action='store_true',help='2000 procedural optimized seed placements per ROI, not part of the 3000000 analysis attempt budget.')
    ap.add_argument('--recover-existing',action='store_true',help='Validate an already-completed command whose previous validation failed; never rerun or overwrite its outputs.')
    ap.add_argument('--subject',nargs='+',choices=SUBJECTS,default=list(SUBJECTS))
    ap.add_argument('--source',nargs='+',choices=SOURCES,default=list(SOURCES))
    ap.add_argument('--repeat',nargs='+',type=int,choices=(1,2),default=[1,2])
    args = ap.parse_args()
    inventory = cases()
    specs = [make_spec(inventory[s],roi,r,args.seed_test) for s in args.subject for roi in args.source for r in ([0] if args.seed_test else args.repeat)]
    if not args.run:
        print(json.dumps(specs,indent=2)); return
    protocol = json.loads(PROTOCOL.read_text())
    if protocol.get('execution_authorized') is not True or not protocol.get('frozen_utc'):
        raise ValueError('Root frozen authorized protocol required')
    phash = sha(PROTOCOL)
    if phash != (BRANCH/'config/protocol.sha256').read_text().strip():
        raise ValueError('Frozen protocol digest mismatch')
    if protocol['attempts_per_batch'] != ATTEMPTS or protocol['total_attempts'] != ATTEMPTS*12:
        raise ValueError('Protocol attempt budget mismatch')
    version = subprocess.run([str(TCKGEN),'-version'],capture_output=True,text=True,check=True)
    if '3.0.8' not in version.stdout+version.stderr:
        raise ValueError('MRtrix 3.0.8 required')
    cache = {}
    for spec in specs:
        if sha(PROTOCOL) != phash:
            raise ValueError('Protocol changed during execution')
        execute(spec,phash,cache,args.recover_existing)


if __name__ == '__main__':
    main()
