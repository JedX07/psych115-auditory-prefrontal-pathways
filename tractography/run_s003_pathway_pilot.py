#!/usr/bin/env python3
"""Frozen-protocol, endpoint-only S003 tractogram feasibility pilot.

Original files are read-only. This module's synthetic-testable helpers never open
participant files implicitly. A run requires an explicit frozen protocol path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

OTHER, PP, PT, MFG, IFG, MIXED = 0, 1, 2, 3, 4, -1
CODE_NAMES = {OTHER: "other", PP: "PP", PT: "PT", MFG: "MFG", IFG: "IFG", MIXED: "mixed"}
SOURCE_NAMES = {PP: "PP", PT: "PT"}
BASE = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def read_tck_endpoints(path, chunk_rows=1_000_000):
    """Validate inline Float32LE TCK and return endpoints plus parent row offsets.

    Validation touches all coordinate rows, but never loads the whole tractogram
    into RAM. NaN terminators and the final all-positive-infinity row are checked.
    """
    path = Path(path)
    header = {}
    with path.open("rb") as f:
        if f.readline().strip() != b"mrtrix tracks":
            raise ValueError("Not an MRtrix tracks file")
        while True:
            line = f.readline()
            if not line or f.tell() > 1_048_576:
                raise ValueError("Missing or excessive TCK header")
            if line.strip() == b"END":
                break
            if b":" in line:
                k, v = line.decode("utf-8").split(":", 1)
                header.setdefault(k.strip(), []).append(v.strip())
        header_end = f.tell()
    if header.get("datatype") != ["Float32LE"]:
        raise ValueError("Only explicit Float32LE supported")
    file_field = header.get("file", [""])[0].split()
    if len(file_field) != 2 or file_field[0] != ".":
        raise ValueError("External TCK payload is not supported")
    offset = int(file_field[1])
    if offset < header_end or (path.stat().st_size - offset) % 12:
        raise ValueError("Invalid TCK payload offset or triplet alignment")
    nrows = (path.stat().st_size - offset) // 12
    if nrows < 2:
        raise ValueError("Empty TCK payload")
    data = np.memmap(path, mode="r", dtype="<f4", offset=offset, shape=(nrows, 3))
    delimiters = []
    eof_rows = []
    for start in range(0, nrows, chunk_rows):
        a = data[start:start + chunk_rows]
        finite = np.isfinite(a).all(axis=1)
        nan = np.isnan(a).all(axis=1)
        eof = np.isposinf(a).all(axis=1)
        if not np.all(finite | nan | eof):
            raise ValueError("Mixed/nonfinite coordinate triplet in TCK")
        delimiters.append(np.flatnonzero(nan).astype(np.int64) + start)
        eof_rows.extend((np.flatnonzero(eof) + start).tolist())
    if eof_rows != [nrows - 1]:
        raise ValueError("TCK requires exactly one final positive-infinity triplet")
    stops = np.concatenate(delimiters)
    declared = int(header.get("count", ["-1"])[0])
    if len(stops) != declared or not len(stops) or stops[-1] != nrows - 2:
        raise ValueError("TCK declared count / delimiters / EOF do not agree")
    starts = np.r_[0, stops[:-1] + 1].astype(np.int64)
    lengths = stops - starts
    if np.any(lengths < 2):
        raise ValueError("Empty or singleton parent streamline")
    endpoints = np.stack([data[starts], data[stops - 1]], axis=1).copy()
    if not np.isfinite(endpoints).all():
        raise ValueError("Nonfinite terminal endpoints")
    return endpoints, starts, stops, data, {
        "header": header, "offset_bytes": offset, "payload_rows": nrows,
        "count": declared, "min_points": int(lengths.min()),
        "max_points": int(lengths.max()), "validated_eof": True,
        "validated_all_triplets": True,
    }


def write_selected_tck(path, data, starts, stops, ids):
    """Copy whole original parent sequences, no clipping or resampling."""
    ids = np.asarray(ids, dtype=np.int64)
    if len(np.unique(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= len(starts)):
        raise ValueError("Invalid/duplicate parent IDs")
    offset = 1000
    header = ("mrtrix tracks\n" + f"count: {len(ids)}\n" +
              "datatype: Float32LE\nfile: . 1000\n" +
              "comment: Full unmodified selected parent streamlines; source IDs in sidecar\nEND\n").encode()
    if len(header) > offset:
        raise ValueError("Header exceeds fixed offset")
    with Path(path).open("xb") as f:
        f.write(header + b"\0" * (offset - len(header)))
        for idx in ids:
            # Include the original NaN delimiter.
            f.write(data[starts[idx]:stops[idx] + 1].tobytes(order="C"))
        f.write(np.full((1, 3), np.inf, dtype="<f4").tobytes())


class EndpointMapper:
    """Exact nearest triangle on the whole right-white mesh, conservative labels."""
    def __init__(self, vertices, faces, vertex_codes, max_capture_mm=3.0,
                 ambiguity_margin_mm=0.25):
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        self.vtk = vtk
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        self.vertex_codes = np.asarray(vertex_codes, dtype=np.int16)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or not np.isfinite(self.vertices).all():
            raise ValueError("Invalid mesh vertices")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3 or np.any(self.faces < 0) or np.any(self.faces >= len(self.vertices)):
            raise ValueError("Invalid triangular mesh")
        if len(self.vertex_codes) != len(self.vertices):
            raise ValueError("Annotation/mesh size mismatch")
        face_codes = self.vertex_codes[self.faces]
        self.face_codes = np.where(np.all(face_codes == face_codes[:, :1], axis=1), face_codes[:, 0], MIXED)
        self.triangles = self.vertices[self.faces]
        self.max_capture_mm = float(max_capture_mm)
        self.ambiguity_margin_mm = float(ambiguity_margin_mm)
        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(self.vertices, deep=True))
        cells = vtk.vtkCellArray()
        packed = np.c_[np.full(len(self.faces), 3), self.faces].astype(np.int64)
        cells.SetCells(len(self.faces), numpy_to_vtkIdTypeArray(packed.ravel(), deep=True))
        self.mesh = vtk.vtkPolyData()
        self.mesh.SetPoints(points)
        self.mesh.SetPolys(cells)
        self.locator = vtk.vtkStaticCellLocator()
        self.locator.SetDataSet(self.mesh)
        self.locator.BuildLocator()

    def source_prefilter(self, points):
        """Safe broad filter only; exact whole-mesh assignment follows.

        Every point within capture distance of a pure source triangle is within
        capture + that triangle's longest edge of at least one source vertex.
        """
        source = np.isin(self.vertex_codes, [PP, PT])
        incident = np.any(source[self.faces], axis=1)
        if not source.any() or not incident.any():
            raise ValueError("Source annotations contain no vertices/triangles")
        t = self.triangles[incident]
        max_edge = max(np.linalg.norm(t[:, a] - t[:, b], axis=1).max()
                       for a, b in [(0, 1), (1, 2), (2, 0)])
        radius = self.max_capture_mm + float(max_edge) + 1e-6
        distances, _ = cKDTree(self.vertices[source]).query(points, distance_upper_bound=radius, workers=2)
        return np.flatnonzero(np.isfinite(distances)), {"radius_mm": radius, "max_incident_edge_mm": float(max_edge)}

    def map_point(self, point):
        from trimesh.triangles import closest_point as triangle_closest_point
        point = np.asarray(point, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("Invalid endpoint")
        closest = [0.0, 0.0, 0.0]
        cell = self.vtk.reference(0)
        subid = self.vtk.reference(0)
        dist2 = self.vtk.reference(0.0)
        self.locator.FindClosestPoint(point, closest, cell, subid, dist2)
        tri = int(cell)
        distance = float(np.sqrt(float(dist2)))
        code = int(self.face_codes[tri])
        # Representative vertex is nearest to exact surface projection on this face.
        corner_distances = np.linalg.norm(self.triangles[tri] - closest, axis=1)
        nearest_corners = np.flatnonzero(corner_distances == corner_distances.min())
        vertex = int(self.faces[tri, nearest_corners].min())
        result = {"code": code, "vertex": vertex, "triangle": tri,
                  "distance_mm": distance, "status": "mapped"}
        if distance > self.max_capture_mm + 1e-8:
            result["status"] = "outside_max_capture"
            return result
        if code == MIXED:
            result["status"] = "mixed_triangle"
            return result
        radius = distance + self.ambiguity_margin_mm
        bounds = np.column_stack((point - radius, point + radius)).ravel().tolist()
        candidates = self.vtk.vtkIdList()
        self.locator.FindCellsWithinBounds(bounds, candidates)
        ids = np.fromiter((candidates.GetId(i) for i in range(candidates.GetNumberOfIds())), dtype=np.int64)
        ids = ids[self.face_codes[ids] != code]
        if len(ids):
            projected = triangle_closest_point(self.triangles[ids], np.broadcast_to(point, (len(ids), 3)))
            rival_dist = np.linalg.norm(projected - point, axis=1)
            if np.any(rival_dist <= radius + 1e-8):
                result["status"] = "competing_triangle"
        return result


def extract_pairs(endpoints, maps, capture_mm):
    """Pair terminal source and frontal endpoint, independent of streamline order."""
    fields = {k: [] for k in ["streamline_id", "source_code", "target_code", "source_end_index",
                              "source_vertex", "target_vertex", "source_triangle", "target_triangle",
                              "source_distance_mm", "target_distance_mm", "source_endpoint_RAS_mm",
                              "target_endpoint_RAS_mm"]}
    counts = {name: {"source_terminal_endpoints": 0, "source_parent_streamlines": 0,
                     "accepted_source_frontal_parents": 0, "opposite_status": {}}
              for name in SOURCE_NAMES.values()}
    source_parents = {code: set() for code in SOURCE_NAMES}
    accepted = set()
    for flat_id, source in maps.items():
        if source["status"] != "mapped" or source["code"] not in SOURCE_NAMES or source["distance_mm"] > capture_mm + 1e-8:
            continue
        idx, end = divmod(int(flat_id), 2)
        code = source["code"]
        group = counts[SOURCE_NAMES[code]]
        group["source_terminal_endpoints"] += 1
        source_parents[code].add(idx)
        target = maps.get(2 * idx + 1 - end)
        if target is None:
            raise ValueError("Opposite endpoint not mapped for a source terminal")
        status = target["status"]
        if status == "mapped" and target["distance_mm"] > capture_mm + 1e-8:
            status = "outside_capture"
        if status == "mapped" and target["code"] not in [MFG, IFG]:
            status = "outside_frontal_domain"
        group["opposite_status"][status] = group["opposite_status"].get(status, 0) + 1
        if status != "mapped":
            continue
        if idx in accepted:
            raise ValueError("Duplicate accepted parent streamline across source pairings")
        accepted.add(idx)
        group["accepted_source_frontal_parents"] += 1
        values = dict(streamline_id=idx, source_code=code, target_code=target["code"],
                      source_end_index=end, source_vertex=source["vertex"], target_vertex=target["vertex"],
                      source_triangle=source["triangle"], target_triangle=target["triangle"],
                      source_distance_mm=source["distance_mm"], target_distance_mm=target["distance_mm"],
                      source_endpoint_RAS_mm=endpoints[idx, end], target_endpoint_RAS_mm=endpoints[idx, 1-end])
        for key, value in values.items():
            fields[key].append(value)
    for code, parents in source_parents.items():
        counts[SOURCE_NAMES[code]]["source_parent_streamlines"] = len(parents)
    for key, values in fields.items():
        dtype = np.float32 if "distance" in key or "RAS_mm" in key else np.int32
        fields[key] = np.asarray(values, dtype=dtype)
        if "RAS_mm" in key:
            fields[key] = fields[key].reshape(-1, 3)
    order = np.argsort(fields["streamline_id"])
    return {k: v[order] for k, v in fields.items()}, counts


def annotation_codes(white_vertices, source_path, dk_path, protocol):
    codes = np.zeros(len(white_vertices), dtype=np.int16)
    for path, groups in [(source_path, {PP: [protocol["sources"]["PP"]], PT: [protocol["sources"]["PT"]]}),
                         (dk_path, {MFG: protocol["targets"]["MFG"], IFG: protocol["targets"]["IFG"]})]:
        labels, _, names = nib.freesurfer.read_annot(str(path))
        names = [n.decode() for n in names]
        if len(labels) != len(codes):
            raise ValueError("Annotation vertex count does not match white mesh")
        for code, requested in groups.items():
            if not all(name in names for name in requested):
                raise ValueError("Requested anatomical label not in annotation")
            mask = np.isin(labels, [names.index(name) for name in requested])
            if not mask.any() or np.any(codes[mask] != OTHER):
                raise ValueError("Empty or overlapping analysis parcels")
            codes[mask] = code
    return codes


def run(protocol_path, expected_protocol_sha256, output_dir):
    start_time = time.monotonic()
    protocol_path = Path(protocol_path)
    actual_protocol_sha256 = sha256(protocol_path)
    if actual_protocol_sha256 != expected_protocol_sha256:
        raise ValueError("Frozen protocol checksum mismatch")
    protocol = json.loads(protocol_path.read_text())
    if not (protocol.get("ready_for_execution") is True and protocol.get("execution_authorized") is True
            and protocol.get("status") == "frozen_before_endpoint_inspection"
            and protocol.get("subject") == "7T_s003" and protocol.get("session") == "SESSION_S003"):
        raise ValueError("Protocol is not an authorized, ready S003 frozen protocol")
    assignment = protocol["endpoint_assignment"]
    if (assignment["primary_capture_mm"] != 2.0 or assignment["max_capture_mm"] != 3.0
            or sorted(assignment["capture_sensitivities_mm"]) != [1.0, 3.0]
            or assignment["competing_label_margin_mm"] != 0.25):
        raise ValueError("This implementation requires the frozen 1/2/3mm, 0.25mm protocol")
    files = protocol["input_files"]
    verified = {}
    for name, record in files.items():
        p = Path(record["path"])
        if not p.is_file() or p.stat().st_size != record["size_bytes"] or sha256(p) != record["sha256"]:
            raise ValueError(f"Frozen input checksum/size mismatch: {name}")
        verified[str(p)] = record["sha256"]
    print("Frozen protocol and all input hashes verified; loading mesh and annotations.", flush=True)
    vertices, faces = nib.freesurfer.read_geometry(files["native_white"]["path"])
    codes = annotation_codes(vertices, files["destrieux_annotation"]["path"], files["dk_annotation"]["path"], protocol)
    mapping_qc = json.loads(Path(files["mapping_qc"]["path"]).read_text())
    matrix = np.asarray(protocol["source_surface_to_DWI_world"], dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.array_equal(matrix, mapping_qc["matrices"]["source_surface_to_DWI_world"]):
        raise ValueError("Mapping matrix is not the pinned reviewed-chain matrix")
    world = nib.affines.apply_affine(matrix, vertices)
    review_vertices, review_faces = nib.freesurfer.read_geometry(files["mapped_white"]["path"])
    ref = nib.load(files["mapped_reference"]["path"])
    review_to_world = ref.affine @ np.linalg.inv(ref.header.get_vox2ras_tkr())
    reviewed_world = nib.affines.apply_affine(review_to_world, review_vertices)
    max_error = float(np.max(np.linalg.norm(world - reviewed_world, axis=1)))
    if not np.array_equal(faces, review_faces) or max_error > 1e-4:
        raise ValueError("World mesh does not reproduce the reviewed mesh")
    mapper = EndpointMapper(world, faces, codes, assignment["max_capture_mm"], assignment["competing_label_margin_mm"])
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite pilot folder: {output_dir}")
    output_dir.mkdir(parents=True)
    status_path = output_dir / "run_status.json"
    write_json(status_path, {"status": "RUNNING", "protocol_sha256": actual_protocol_sha256,
                             "subject": "7T_s003", "session": "SESSION_S003"})
    try:
        (output_dir / "frozen_protocol.json").write_bytes(protocol_path.read_bytes())
        (output_dir / "review_record_at_run.json").write_bytes(Path(files["review_record"]["path"]).read_bytes())
        print("Reading and validating terminal endpoints from the frozen corrected TCK.", flush=True)
        endpoints, starts, stops, data, tck_info = read_tck_endpoints(files["tractogram"]["path"])
        if tck_info["count"] != 1_000_000:
            raise ValueError("Expected exactly one million corrected parent streamlines")
        flat_endpoints = endpoints.reshape(-1, 3)
        candidate_ids, prefilter = mapper.source_prefilter(flat_endpoints)
        print(f"Validated {len(endpoints)} parents; {len(candidate_ids)} broad source-endpoint candidates.", flush=True)
        maps = {}
        for n, flat_id in enumerate(candidate_ids):
            maps[int(flat_id)] = mapper.map_point(flat_endpoints[flat_id])
            if n and n % 5000 == 0:
                print(f"Assigned {n}/{len(candidate_ids)} broad source candidates.", flush=True)
        source_candidate_status = {}
        for item in maps.values():
            key = item["status"]
            source_candidate_status[key] = source_candidate_status.get(key, 0) + 1
        opposite_ids = set()
        for flat_id, item in maps.items():
            if item["status"] == "mapped" and item["code"] in SOURCE_NAMES:
                opposite_ids.add(flat_id ^ 1)
        for flat_id in sorted(opposite_ids - maps.keys()):
            maps[flat_id] = mapper.map_point(flat_endpoints[flat_id])
        counts = {}
        pair_files = {}
        parent_exports = {}
        for capture in [1.0, 2.0, 3.0]:
            fields, counts[str(int(capture))] = extract_pairs(endpoints, maps, capture)
            pair_path = output_dir / f"pairs_r{int(capture)}mm.npz"
            np.savez_compressed(pair_path, **fields)
            pair_files[str(int(capture))] = str(pair_path)
            print(f"Capture {capture:g}mm paired counts: " + str({k:v['accepted_source_frontal_parents'] for k,v in counts[str(int(capture))].items()}), flush=True)
            if capture == 2.0:
                for code, name in SOURCE_NAMES.items():
                    ids = fields["streamline_id"][fields["source_code"] == code]
                    tck_path = output_dir / f"{name}_to_MFG_IFG_primary_full_parents.tck"
                    write_selected_tck(tck_path, data, starts, stops, ids)
                    ids_path = output_dir / f"{name}_primary_parent_streamline_ids.npy"
                    np.save(ids_path, ids)
                    parent_exports[name] = {"path": str(tck_path), "ids_path": str(ids_path), "count": len(ids),
                                            "whole_original_parent_streamlines": True}
        map_ids = np.asarray(sorted(maps), dtype=np.int32)
        np.savez_compressed(output_dir / "evaluated_endpoint_assignments.npz", endpoint_flat_id=map_ids,
                            code=np.asarray([maps[i]["code"] for i in map_ids], dtype=np.int16),
                            vertex=np.asarray([maps[i]["vertex"] for i in map_ids], dtype=np.int32),
                            triangle=np.asarray([maps[i]["triangle"] for i in map_ids], dtype=np.int32),
                            distance_mm=np.asarray([maps[i]["distance_mm"] for i in map_ids], dtype=np.float32),
                            status=np.asarray([maps[i]["status"] for i in map_ids], dtype="U24"))
        if sha256(protocol_path) != actual_protocol_sha256:
            raise ValueError("Protocol changed during execution")
        outputs = {str(p): sha256(p) for p in output_dir.iterdir() if p.is_file() and p != status_path}
        completion = {
            "status": "COMPLETE_ENDPOINT_FEASIBILITY", "subject": "7T_s003", "session": "SESSION_S003",
            "protocol_sha256": actual_protocol_sha256, "protocol_path": str(protocol_path),
            "script_sha256": sha256(__file__), "input_sha256": verified, "output_sha256": outputs,
            "pair_files": pair_files, "per_capture_counts": counts, "source_codes": {"PP": PP, "PT": PT},
            "target_codes": {"MFG": MFG, "IFG": IFG}, "unique_parent_per_radius": True,
            "source_membership": "terminal endpoints only, either order; no interior intersections",
            "whole_right_mesh_assignment": True, "mapping_max_reviewed_world_error_mm": max_error,
            "safe_source_prefilter": prefilter, "source_prefilter_candidates": len(candidate_ids),
            "source_candidate_assignment_status_counts": source_candidate_status,
            "total_evaluated_endpoints": len(maps), "tck_validation": tck_info,
            "parent_exports": parent_exports, "elapsed_seconds": time.monotonic() - start_time,
            "route_visual_review_performed": False, "biological_absence_inference": False,
            "limitations": ["Counts indicate computational support, not axon numbers or connection strength.",
                            "No left-hemisphere mesh competition is evaluated; the frozen scope is right white.",
                            "Same-parcel opposing-bank ambiguity can remain.",
                            "Nonempty geometric assignments require route review and do not establish auditory function.",
                            "Surface footprint metrics and the prespecified support floor are evaluated separately."]}
        write_json(output_dir / "completion.json", completion)
        write_json(status_path, {"status": completion["status"], "protocol_sha256": actual_protocol_sha256,
                                 "elapsed_seconds": completion["elapsed_seconds"]})
        print(f"Completed endpoint pilot: {output_dir / 'completion.json'}", flush=True)
        return completion
    except Exception as exc:
        write_json(status_path, {"status": "FAILED", "error": str(exc), "protocol_sha256": actual_protocol_sha256})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--expected-protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, default=BASE / "results/s003_pathway_pilot_2026-11-27")
    args = parser.parse_args()
    run(args.protocol, args.expected_protocol_sha256, args.output_dir)


if __name__ == "__main__":
    main()
