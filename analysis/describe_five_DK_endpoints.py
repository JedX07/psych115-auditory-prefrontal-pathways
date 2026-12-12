#!/path/to/home/fsl/bin/python3
"""Describe raw final-QC target vertices in the five already used frontal DK parcels."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import nibabel as nib

B = Path(__file__).resolve().parents[1]
PROJECT = B.parent
CASES = {'7T_s026': 'SESSION_S026', '7T_s029': 'SESSION_S029', '7T_s030': 'SESSION_S030'}
PARCELS = ('caudalmiddlefrontal', 'rostralmiddlefrontal', 'parsopercularis', 'parstriangularis', 'parsorbitalis')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    out = B / 'descriptive_endpoint_locations'
    assert not out.exists(), 'Refusing to overwrite descriptive outputs'
    checked = {}
    def read(path):
        checked[str(path)] = sha(path)
        return json.loads(Path(path).read_text())
    frozen = read(B / 'config/protocol.frozen.json')
    assert checked[str(B / 'config/protocol.frozen.json')] == (B / 'config/protocol.sha256').read_text().strip()
    count_path = B / 'comparison_primary/endpoint_counts.csv'
    checked[str(count_path)] = sha(count_path)
    with count_path.open() as f:
        canonical = {(x['subject'], x['source'], int(x['repeat'])): x for x in csv.DictReader(f)}
    rows = []
    for subject, session in CASES.items():
        protocol_path = PROJECT / f'results/{subject.removeprefix("7T_")}_pathway_pilot_2026-11-27/frozen_protocol.json'
        protocol = read(protocol_path)
        assert checked[str(protocol_path)] == frozen['preserved_original_files'][str(protocol_path)]
        assert (protocol['subject'], protocol['session']) == (subject, session)
        ap = protocol['input_files']['dk_annotation']
        annot_path = Path(ap['path'])
        checked[str(annot_path)] = sha(annot_path)
        assert checked[str(annot_path)] == ap['sha256']
        labels, _, names = nib.freesurfer.read_annot(annot_path)
        names = [n.decode() for n in names]
        parcel_ids = [names.index(n) for n in PARCELS]
        for source in ('PP', 'PT'):
            for repeat in (1, 2):
                run = B / 'runs' / subject / source / f'repeat{repeat}'
                q = read(run / 'qc/summary.json')
                assert (q['subject'], q['session'], q['source'], q['repeat']) == (subject, session, source, repeat)
                assert q['status'] == 'COMPLETE_ANATOMICAL_GEOMETRIC_QC' and q['pending_union'] == 0
                pair_path = run / 'qc/pairs_capture_2mm.npz'
                checked[str(pair_path)] = sha(pair_path)
                assert checked[str(pair_path)] == q['output_sha256'][str(pair_path)]
                with np.load(pair_path, allow_pickle=False) as p:
                    ids, verts, codes = p['streamline_id'], p['target_vertex'], p['target_code']
                    assert len(ids) == len(np.unique(ids))
                    assert np.isin(labels[verts], parcel_ids).all()
                    counts = [int(np.sum(labels[verts] == j)) for j in parcel_ids]
                    assert sum(counts) == len(ids)
                    assert counts[0] + counts[1] == int(np.sum(codes == 3))
                    assert sum(counts[2:]) == int(np.sum(codes == 4))
                reference = canonical[subject, source, repeat]
                assert int(reference['unique_run_local_parents']) == len(ids)
                assert int(reference['MFG_count']) == sum(counts[:2])
                assert int(reference['IFG_count']) == sum(counts[2:])
                rows.append({'subject': subject, 'session': session, 'source': source, 'repeat': repeat,
                             'phase': 'anatomical_qc', 'total_QC_paths': len(ids),
                             **dict(zip(PARCELS, counts)), 'MFG_endpoint_fraction': sum(counts[:2])/len(ids) if len(ids) else None})
    assert all(sha(p) == digest for p, digest in checked.items())
    out.mkdir()
    csv_path = out / 'five_DK_parcel_endpoint_counts.csv'
    with csv_path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    text_path = out / 'measurement_notes.txt'
    text_path.write_text(
        'Descriptive right-hemisphere frontal endpoint locations, anatomical QC, 2-mm capture.\n'
        'Each accepted run-local parent is counted once, using the DK annotation at its mapped representative target vertex.\n'
        'These are raw counts from all accepted paths, not matched counts or surface-area coverage. Counts depend on reconstruction yield.\n'
        'The first two parcels form the previously defined coarse MFG target; the last three form the IFG target.\n'
        'No additional functional localization, hypothesis test, or decision threshold is introduced.\n'
        'Parcel totals independently agree with the existing primary comparison MFG/IFG endpoint counts for all 12 runs.\n')
    result = {'status': 'COMPLETE_DESCRIPTIVE_FIVE_DK_COUNTS', 'rows': len(rows),
              'script_sha256': sha(__file__), 'input_sha256': checked,
              'output_sha256': {str(p): sha(p) for p in (csv_path, text_path)}}
    with (out / 'manifest.json').open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps({'status': result['status'], 'output': str(out)}))

if __name__ == '__main__':
    main()
