#!/usr/bin/env python3
"""Build anatomically restricted continuous GMWMI seeds; never edits sources.

The 2 mm white-surface band is an operational pilot choice, not a validated
functional border or the ACT interface itself. MRtrix may optimize initial
points outside this support; successful seed and final endpoint audits remain
mandatory. The `>0` check below only skips zero-valued computations; it is not
a binarization or a seed definition.
"""
from pathlib import Path
import sys, json, datetime, collections
import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates

BRANCH = Path(__file__).resolve().parents[1]
BASE = BRANCH.parent
sys.path.insert(0, str(BASE / 'scripts'))
from run_s003_pathway_pilot import EndpointMapper, annotation_codes, sha256, write_json
from surface_metrics import vertex_areas_mm2


def record(path, expected=None):
    path = Path(path)
    h = sha256(path)
    if expected is not None and h != expected:
        raise ValueError(f'Input hash changed: {path}')
    return dict(path=str(path), sha256=h, size_bytes=path.stat().st_size)


def run_case(case):
    subject, session = case['subject'], case['session']
    suffix = subject.replace('7T_', '')
    protocol_path = BASE / f'results/{suffix}_pathway_pilot_2026-11-27/frozen_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    assert protocol['subject'] == subject and protocol['session'] == session
    output = BRANCH / 'seed_regions' / subject
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    output.mkdir(parents=True)
    files = protocol['input_files']
    pinned = {'parent_endpoint_protocol': record(protocol_path)}
    for name in ['native_white', 'native_orig', 'destrieux_annotation', 'dk_annotation', 'mapping_qc', 'mapped_white', 'mapped_reference']:
        pinned[name] = record(files[name]['path'], files[name]['sha256'])
    for name in ['reference', 'gmwmi', 'five_tt', 'matrix']:
        source = case['local_inputs'][name]
        pinned[name] = record(source['path'], source['sha256'])
    native, faces = nib.freesurfer.read_geometry(pinned['native_white']['path'])
    codes = annotation_codes(native, pinned['destrieux_annotation']['path'], pinned['dk_annotation']['path'], protocol)
    transform = np.asarray(protocol['source_surface_to_DWI_world'])
    mapping = json.loads(Path(pinned['mapping_qc']['path']).read_text())
    assert np.array_equal(transform, mapping['matrices']['source_surface_to_DWI_world'])
    world = nib.affines.apply_affine(transform, native)
    review, review_faces = nib.freesurfer.read_geometry(pinned['mapped_white']['path'])
    mapped_ref = nib.load(pinned['mapped_reference']['path'])
    reviewed_world = nib.affines.apply_affine(mapped_ref.affine @ np.linalg.inv(mapped_ref.header.get_vox2ras_tkr()), review)
    review_error = float(np.linalg.norm(world-reviewed_world, axis=1).max())
    assert np.array_equal(faces, review_faces) and review_error < 1e-4
    areas = vertex_areas_mm2(native, faces)
    mapper = EndpointMapper(world, faces, codes, max_capture_mm=2., ambiguity_margin_mm=.25)
    image = nib.load(pinned['gmwmi']['path'])
    reference = nib.load(pinned['reference']['path'])
    five = nib.load(pinned['five_tt']['path'])
    data = image.get_fdata(dtype=np.float32)
    assert data.shape == reference.shape[:3] == five.shape[:3]
    assert np.max(np.abs(image.affine-reference.affine)) < 1e-4
    assert np.max(np.abs(image.affine-five.affine)) < 1e-4
    assert np.isfinite(data).all() and data.min() >= 0 and data.max() <= 1
    inv = np.linalg.inv(image.affine)
    source_voxels = nib.affines.apply_affine(inv, world[np.isin(codes, [1,2])])
    # Safe axis-aligned candidate box: 2 mm capture plus an extra full voxel.
    margin = 2. / np.linalg.norm(image.affine[:3,:3], axis=0) + 1
    lo = np.maximum(np.floor(source_voxels.min(0)-margin).astype(int), 0)
    hi = np.minimum(np.ceil(source_voxels.max(0)+margin).astype(int)+1, data.shape)
    ijk = np.indices(tuple(hi-lo)).reshape(3,-1).T + lo
    ijk = ijk[data[tuple(ijk.T)] > 0]
    points = nib.affines.apply_affine(image.affine, ijk)
    keep, prefilter = mapper.source_prefilter(points)
    ijk, points = ijk[keep], points[keep]
    print(subject, 'mapping', len(points), 'positive GMWMI candidate voxel centers', flush=True)
    maps = [mapper.map_point(p) for p in points]
    mapped_codes = np.asarray([m['code'] for m in maps], np.int16)
    status = np.asarray([m['status'] for m in maps], dtype='U24')
    distances = np.asarray([m['distance_mm'] for m in maps])
    triangles = np.asarray([m['triangle'] for m in maps], np.int32)
    np.savez_compressed(output/'voxel_assignment_audit.npz', ijk=ijk, world_RAS_mm=points,
                        code=mapped_codes, status=status, distance_mm=distances, triangle=triangles)
    normal = np.zeros_like(native)
    face_normal = np.cross(native[faces[:,1]]-native[faces[:,0]], native[faces[:,2]]-native[faces[:,0]])
    for j in range(3): np.add.at(normal, faces[:,j], face_normal)
    normal /= np.linalg.norm(normal,axis=1)[:,None]
    normal = normal @ transform[:3,:3].T
    normal /= np.linalg.norm(normal,axis=1)[:,None]
    offset_mm = np.linspace(-2,2,17)
    outputs, supports = {}, []
    for code,name in [(1,'PP'),(2,'PT')]:
        accepted = (mapped_codes == code) & (status == 'mapped') & (distances <= 2.+1e-8)
        assert accepted.any()
        selected_ijk = ijk[accepted]
        out = np.zeros_like(data)
        out[tuple(selected_ijk.T)] = data[tuple(selected_ijk.T)]
        supports.append(out > 0)
        assert np.all(out[out>0] == data[out>0])
        assert np.unique(out[out>0]).size > 2 and not np.any(out == 1)
        path = output/f'{name}_gmwmi_continuous.nii.gz'
        header = image.header.copy()
        header.set_data_dtype(np.float32)
        header['descrip'] = b'Continuous GMWMI restricted to pure PP/PT nearest white triangle <=2mm'
        saved = nib.Nifti1Image(out, image.affine, header)
        saved.set_qform(image.get_qform(), int(image.header['qform_code']))
        saved.set_sform(image.get_sform(), int(image.header['sform_code']))
        nib.save(saved, path)
        reloaded = nib.load(path)
        assert np.array_equal(np.asarray(reloaded.dataobj), out)
        assert np.array_equal(reloaded.affine, image.affine)
        source = codes == code
        source_area = areas[source].sum()
        source_points = world[source]
        nearest,_ = cKDTree(points[accepted]).query(source_points)
        profiles = source_points[:,None,:] + normal[source,None,:]*offset_mm[None,:,None]
        v = nib.affines.apply_affine(inv, profiles.reshape(-1,3))
        profile_values = map_coordinates(out, v.T, order=1, mode='constant',cval=0,prefilter=False).reshape(len(source_points),-1)
        vertex_values = profile_values[:,8]
        pure = mapper.face_codes == code
        pure_face_area = np.linalg.norm(face_normal[pure],axis=1).sum()/2
        outputs[name] = {
            **record(path), 'source_code':code, 'positive_voxels':int(accepted.sum()),
            'voxel_support_volume_mm3':float(accepted.sum()*abs(np.linalg.det(image.affine[:3,:3]))),
            'preserved_original_values_exactly':True, 'unique_positive_values':int(np.unique(out[out>0]).size),
            'positive_value_min_mean_max':[float(out[out>0].min()),float(out[out>0].mean()),float(out.max())],
            'continuous_weight_sum':float(out.astype(float).sum()),
            'max_voxel_center_surface_distance_mm':float(distances[accepted].max()),
            'parcel_vertices':int(source.sum()),'parcel_white_area_mm2':float(source_area),
            'pure_triangle_area_mm2':float(pure_face_area),
            'parcel_area_fraction_nearest_positive_voxel_center_within_1mm':float(areas[source][nearest<=1].sum()/source_area),
            'parcel_area_fraction_nearest_positive_voxel_center_within_2mm':float(areas[source][nearest<=2].sum()/source_area),
            'parcel_area_fraction_positive_trilinear_weight_at_white':float(areas[source][vertex_values>0].sum()/source_area),
            'parcel_area_fraction_positive_profile_within_2mm':float(areas[source][profile_values.max(1)>0].sum()/source_area),
            'parcel_area_fraction_profile_max_ge_0p05':float(areas[source][profile_values.max(1)>=.05].sum()/source_area),
            'support_world_bounds_mm':[points[accepted].min(0).tolist(),points[accepted].max(0).tolist()],
        }
        np.savez_compressed(output/f'{name}_surface_support_audit.npz', vertex_id=np.flatnonzero(source),
                            vertex_area_mm2=areas[source], nearest_positive_voxel_center_distance_mm=nearest,
                            normal_offsets_mm=offset_mm,continuous_seed_profile=profile_values)
        print(subject,name,'positive voxels',int(accepted.sum()),'support fraction within 2mm',outputs[name]['parcel_area_fraction_nearest_positive_voxel_center_within_2mm'], flush=True)
    assert not np.any(supports[0] & supports[1])
    summary = dict(subject=subject,session=session,input_files=pinned,
                   source_surface_to_DWI_world=transform.tolist(),mapping_max_reviewed_error_mm=review_error,
                   grid_shape=list(data.shape),affine=image.affine.tolist(),
                   affine_max_difference_from_reference=float(np.abs(image.affine-reference.affine).max()),
                   candidate_count=len(points),candidate_status_counts=dict(collections.Counter(status.tolist())),
                   safe_prefilter=prefilter,outputs=outputs,pp_pt_positive_voxel_overlap=0,
                   rule='At voxel centers: exact closest triangle over whole right white mesh; all three vertices share PP/PT; no rival analysis-code triangle within closest distance +0.25 mm; white distance <=2 mm. Retain original continuous GMWMI values exactly, set rest to zero.',
                   limitations=['2 mm band is an operational anatomical transfer rule, not functional validation.',
                                'Partial-volume interpolation extends nonzero weight beyond accepted voxel centers.',
                                'ACT seed optimization can move seed outside original parcel support; inspect output_seeds and final terminal source membership.',
                                'No left-hemisphere nearest-surface competition; these selected lateral auditory regions are right hemisphere.'],
                   completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),script_sha256=sha256(__file__))
    write_json(output/'summary.json', summary)
    return summary


if __name__ == '__main__':
    inventory_path = BASE/'scilpy_2026-11-27/provenance/active_three_tracking_input_inventory.json'
    inventory = json.loads(inventory_path.read_text())
    cases = [run_case(c) for c in inventory['cases']]
    write_json(BRANCH/'seed_regions/manifest.json',dict(status='COMPLETE_CONTINUOUS_ANATOMICAL_SEED_CONSTRUCTION',
               inventory=record(inventory_path),script=record(__file__),cases=cases))
