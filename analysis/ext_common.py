#!/usr/bin/env python3
"""Shared, independently written measurement code for the coverage extension.

Nothing here imports the frozen measurement classes. Geometry, vertex areas and
2-mm mesh neighbourhoods are recomputed from the hash-pinned native surfaces.
The frozen implementation is loaded only by 01_reproduce_baseline.py, as a
cross-check. Read SPEC.md first.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

EXT = Path(__file__).resolve().parents[1]
R = EXT.parent
B1 = R / 'targeted_gmwmi_250k_2026-11-28'
B2 = R / 'targeted_gmwmi_250k_additional_2026-11-28'
OUT = EXT / 'outputs'

# participant -> (session, branch)
CASES = {
    '7T_s003': ('SESSION_S003', B2),
    '7T_s017': ('SESSION_S017', B2),
    '7T_s026': ('SESSION_S026', B1),
    '7T_s029': ('SESSION_S029', B1),
    '7T_s030': ('SESSION_S030', B1),
}
PARCELS = ['caudalmiddlefrontal', 'rostralmiddlefrontal',
           'parsopercularis', 'parstriangularis', 'parsorbitalis']
MFG, IFG = PARCELS[:2], PARCELS[2:]
PP_NAME, PT_NAME = 'G_temp_sup-Plan_polar', 'G_temp_sup-Plan_tempo'
KEYS = [(1, 'PP'), (1, 'PT'), (2, 'PP'), (2, 'PT')]   # frozen RNG visiting order
RADIUS_MM = 2.0
DRAWS, SEED, FLOOR = 200, 115, 20
PUBLISHED_M = {'7T_s003': 64, '7T_s017': 124, '7T_s026': 233, '7T_s029': 675, '7T_s030': 62}
PUBLISHED_DELTA_PP = {   # percentage points, from the v4 paper / handoff
    '7T_s003': -2.795099145670397, '7T_s017': -7.034238450399622,
    '7T_s026': -4.448038704830443, '7T_s029': -11.068054929443164,
    '7T_s030': -4.728427599742467,
}

LINEAGE: dict[str, str] = {}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def pinned(path, digest=None):
    """Record a file's hash; if a pinned digest is supplied it must match."""
    path = Path(path)
    actual = sha256(path)
    if digest is not None:
        require(actual == digest, f'Pinned input changed: {path}')
    previous = LINEAGE.setdefault(str(path), actual)
    require(previous == actual, f'Input changed during run: {path}')
    return path


def geometry_protocol(subject):
    session, branch = CASES[subject]
    if branch == B1:
        path = R / f'results/{subject.removeprefix("7T_")}_pathway_pilot_2026-11-27/frozen_protocol.json'
        plan = json.loads(pinned(B1 / 'config/protocol.frozen.json').read_text())
        pinned(path, plan['preserved_original_files'][str(path)])
    else:
        plan = json.loads(pinned(B2 / 'config/protocol.frozen.json').read_text())
        record = plan['geometry_protocols'][subject]
        path = pinned(record['path'], record['sha256'])
    protocol = json.loads(path.read_text())
    require((protocol['subject'], protocol['session'], protocol['hemisphere']) == (subject, session, 'right'),
            'Geometry protocol identity mismatch')
    require(protocol['sources'] == {'PP': PP_NAME, 'PT': PT_NAME}
            and protocol['targets'] == {'MFG': MFG, 'IFG': IFG}, 'Atlas definitions differ from the paper')
    return protocol


class Anatomy:
    """Native right white surface, atlas masks, areas and 2-mm neighbourhoods."""

    def __init__(self, subject):
        self.subject = subject
        files = geometry_protocol(subject)['input_files']
        white = pinned(files['native_white']['path'], files['native_white']['sha256'])
        dk_path = pinned(files['dk_annotation']['path'], files['dk_annotation']['sha256'])
        dx_path = pinned(files['destrieux_annotation']['path'], files['destrieux_annotation']['sha256'])
        self.vertices, self.faces = nib.freesurfer.read_geometry(str(white))
        self.vertices = self.vertices.astype(np.float64)
        n = len(self.vertices)
        dk, _, dk_names = nib.freesurfer.read_annot(str(dk_path))
        dx, _, dx_names = nib.freesurfer.read_annot(str(dx_path))
        dk_names = [x.decode() for x in dk_names]
        dx_names = [x.decode() for x in dx_names]
        require(len(dk) == len(dx) == n, 'Annotation / mesh vertex count mismatch')
        require(len(set(dk_names)) == len(dk_names), 'Ambiguous DK names')
        self.parcel = {p: dk == dk_names.index(p) for p in PARCELS}
        self.mfg = self.parcel[MFG[0]] | self.parcel[MFG[1]]
        self.ifg = self.parcel[IFG[0]] | self.parcel[IFG[1]] | self.parcel[IFG[2]]
        self.domain = self.mfg | self.ifg
        require(sum(m.sum() for m in self.parcel.values()) == self.domain.sum(), 'Parcels overlap')
        self.pp, self.pt = dx == dx_names.index(PP_NAME), dx == dx_names.index(PT_NAME)
        self.dk_index_at_vertex = dk
        self.dk_names = dk_names

        # vertex area: one third of every incident triangle
        tri = self.vertices[self.faces]
        face_area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        require(np.all(face_area > 0), 'Degenerate triangle')
        self.area = np.bincount(self.faces.ravel(), weights=np.repeat(face_area / 3.0, 3), minlength=n)

        # undirected mesh-edge graph with Euclidean edge lengths
        e = np.vstack((self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]))
        e = np.unique(np.sort(e, axis=1), axis=0)
        w = np.linalg.norm(self.vertices[e[:, 0]] - self.vertices[e[:, 1]], axis=1)
        self.graph = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                                shape=(n, n)).tocsr()
        self._cache: dict[int, np.ndarray] = {}
        self.region_area = {**{p: float(self.area[m].sum()) for p, m in self.parcel.items()},
                            'MFG': float(self.area[self.mfg].sum()), 'IFG': float(self.area[self.ifg].sum())}

    def neighbourhood(self, vertex):
        """Frontal-domain vertices within RADIUS_MM of `vertex` along mesh edges."""
        vertex = int(vertex)
        if vertex not in self._cache:
            d = dijkstra(self.graph, directed=False, indices=vertex, limit=RADIUS_MM)
            near = np.flatnonzero(np.isfinite(d))
            self._cache[vertex] = near[self.domain[near]]
        return self._cache[vertex]

    def footprint(self, target_vertices):
        """Boolean whole-surface mask: union of clipped 2-mm neighbourhoods."""
        mask = np.zeros(len(self.area), dtype=bool)
        for v in np.unique(target_vertices):
            mask[self.neighbourhood(v)] = True
        return mask

    def coverage(self, mask):
        """Coverage fraction of every parcel and of MFG / IFG for one footprint."""
        out = {p: float(self.area[mask & m].sum()) / self.region_area[p] for p, m in self.parcel.items()}
        out['MFG'] = float(self.area[mask & self.mfg].sum()) / self.region_area['MFG']
        out['IFG'] = float(self.area[mask & self.ifg].sum()) / self.region_area['IFG']
        return out

    def contrast_weights(self):
        """w[p] such that Delta = sum_p w[p] * (C[PT,p] - C[PP,p])."""
        w = {p: self.region_area[p] / self.region_area['MFG'] for p in MFG}
        w.update({p: -self.region_area[p] / self.region_area['IFG'] for p in IFG})
        return w


def run_dir(subject, source, repeat):
    return CASES[subject][1] / 'runs' / subject / source / f'repeat{repeat}'


def primary_pools(subject, anatomy):
    """The exact anatomical-QC pools of the published primary comparison.

    Follows the branch's primary manifest (mapped pair table restricted to the
    accepted 2-mm IDs), sorted by run-local ID, and cross-checks qc/pairs.
    """
    session, branch = CASES[subject]
    manifest = json.loads(pinned(branch / 'config/primary_comparison_manifest.json').read_text())
    records = manifest['records'] if isinstance(manifest, dict) else manifest
    pools = {}
    for record in records:
        if record['subject'] != subject:
            continue
        require(record['session'] == session and record.get('phase', 'anatomical_qc') == 'anatomical_qc',
                'Unexpected manifest record')
        source, repeat = record['source'], int(record['repeat'])
        rd = run_dir(subject, source, repeat)
        pair_path = pinned(record['pairs']['path'], record['pairs']['sha256'])
        ids_path = pinned(record['accepted_ids']['path'], record['accepted_ids']['sha256'])
        require(pair_path == rd / 'endpoint_analysis/pairs_capture_2mm.npz'
                and ids_path == rd / 'qc/accepted_ids_capture_2mm.npy', 'Manifest path is not the canonical run file')
        with np.load(pair_path, allow_pickle=False) as z:
            pairs = {k: z[k] for k in z.files}
        ids = np.load(ids_path, allow_pickle=False)
        require(len(np.unique(ids)) == len(ids) and np.isin(ids, pairs['streamline_id']).all(), 'Bad accepted IDs')
        keep = np.isin(pairs['streamline_id'], ids)
        pairs = {k: v[keep] for k, v in pairs.items()}
        order = np.argsort(pairs['streamline_id'], kind='stable')
        pairs = {k: v[order] for k, v in pairs.items()}
        require(len(np.unique(pairs['streamline_id'])) == len(pairs['streamline_id']), 'Duplicate run-local IDs')
        # same pool as the QC pair table and retained-ID list named in the handoff
        with np.load(pinned(rd / 'qc/pairs_capture_2mm.npz'), allow_pickle=False) as z:
            qc_pairs = {k: z[k] for k in z.files}
        qo = np.argsort(qc_pairs['streamline_id'], kind='stable')
        require(all(np.array_equal(pairs[k], qc_pairs[k][qo]) for k in pairs), 'qc/pairs differs from manifest pool')
        retained = np.load(pinned(rd / 'qc/retained_ids.npy'), allow_pickle=False)
        require(np.array_equal(np.sort(retained), pairs['streamline_id']), 'qc/retained_ids differs from manifest pool')
        # identity and anatomy checks, independent of the frozen validators
        run = json.loads(pinned(rd / 'run.json').read_text())['spec']
        require((run['subject'], run['session'], run['source_roi'], run['repeat'], run['seed_test'])
                == (subject, session, source, repeat, False), 'Run identity mismatch')
        require(np.all(pairs['source_code'] == {'PP': 1, 'PT': 2}[source]), 'Cross-source rows')
        src_mask = anatomy.pp if source == 'PP' else anatomy.pt
        require(src_mask[pairs['source_vertex']].all(), 'Source vertex outside its Destrieux parcel')
        require(anatomy.domain[pairs['target_vertex']].all(), 'Target vertex outside the frontal domain')
        require(np.array_equal(pairs['target_code'], np.where(anatomy.mfg[pairs['target_vertex']], 3, 4)),
                'Target code disagrees with DK label')
        require(np.all(pairs['target_distance_mm'] <= 2.0 + 1e-6) and np.all(pairs['source_distance_mm'] <= 2.0 + 1e-6),
                'Endpoint beyond 2-mm capture')
        pools[repeat, source] = pairs
    require(set(pools) == set(KEYS), 'Incomplete source-by-batch pools')
    return pools


def alpha05_ids(subject, source, repeat, pool_ids):
    """Validated alpha = 0.5 retained run-local IDs for one pool."""
    session, _ = CASES[subject]
    d = run_dir(subject, source, repeat) / 'scilpy_alpha_0p5'
    summary = json.loads(pinned(d / 'summary.json').read_text())
    require((summary['subject'], summary['session'], summary['source'], summary['repeat'], summary['alpha'])
            == (subject, session, source, repeat, 0.5), 'alpha 0.5 identity mismatch')
    require(summary['status'] == 'COMPLETE_POST_ANATOMICAL_QC_SCILPY_SENSITIVITY'
            and summary['anatomical_QC_applied_first'] is True
            and summary['primary_results_modified'] is False, 'alpha 0.5 run not a completed post-QC sensitivity')
    ids_path = pinned(d / 'accepted_ids.npy', summary['output_sha256'][str(d / 'accepted_ids.npy')])
    rej_path = pinned(d / 'rejected_ids.npy', summary['output_sha256'][str(d / 'rejected_ids.npy')])
    ids, rej = np.load(ids_path, allow_pickle=False), np.load(rej_path, allow_pickle=False)
    require(summary['input_count'] == len(pool_ids) and summary['retained_count'] == len(ids)
            and summary['rejected_count'] == len(rej), 'alpha 0.5 counts disagree with summary')
    require(np.array_equal(np.sort(np.r_[ids, rej]), np.sort(pool_ids)),
            'alpha 0.5 accepted + rejected do not partition the anatomical-QC pool')
    require(len(np.unique(ids)) == len(ids), 'Duplicate alpha 0.5 IDs')
    return np.sort(ids)


def t_interval(values, level=0.95):
    """Mean, sample SD and t-based interval; participants are the units."""
    from scipy import stats
    x = np.asarray(values, dtype=float)
    n = len(x)
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    t = float(stats.t.ppf(0.5 + level / 2, n - 1))
    half = t * sd / np.sqrt(n)
    return {'n': n, 'df': n - 1, 'mean': mean, 'sd': sd, 't_crit': t, 'lo': mean - half, 'hi': mean + half}


def write_lineage(name):
    for path, digest in LINEAGE.items():
        require(sha256(path) == digest, f'Input changed during run: {path}')
    (OUT / name).write_text(json.dumps({'sha256': dict(sorted(LINEAGE.items()))}, indent=1) + '\n')
