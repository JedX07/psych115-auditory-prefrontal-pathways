#!/usr/bin/env python3
"""Area-weighted endpoint measurements for one participant and one surface.

This module implements the submitted Psych115 estimands. It does NOT reconstruct
surfaces, select atlas parcels, map streamlines to vertices, or approve anatomy.
Those inputs and their provenance must be established before calling it. All
coordinates used to calculate surface area must be in millimetres. All masks must
refer to the same ordered native-surface vertices, at the same mapping resolution.

Coverage is a fraction of target SURFACE AREA, not a vertex/streamline count or a
measure of biological connection strength. The participant is the analysis unit.

Failure contract:
* Malformed arrays, nonfinite geometry, zero-area targets, and invalid atlas
  definitions raise ValueError/TypeError. Callers must record technical failure.
* Missing/unapproved/empty source footprints return a non-estimable Metric with
  value=None. They are never silently entered as zero coverage.
* A valid, nonempty footprint may have zero coverage in a particular target.
* Jaccard requires nonempty, positive-area footprints from BOTH sources in the
  common PFC domain. Nonempty disjoint footprints correctly yield zero overlap.

The reconstruction_valid flag is a caller-supplied QC determination, NOT a test
performed by this module. Passing True does not establish anatomical validity.
"""

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Metric:
    value: Optional[float]
    status: str
    reason: Optional[str] = None

    @classmethod
    def unavailable(cls, reason):
        return cls(None, "non_estimable", reason)


def _areas(values):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or a.size == 0:
        raise ValueError("vertex areas must be a nonempty one-dimensional array")
    if not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("vertex areas must be finite and nonnegative")
    if not np.isfinite(a.sum()) or a.sum() <= 0:
        raise ValueError("surface must have positive finite total area")
    return a


def _mask(values, size, name):
    a = np.asarray(values)
    if a.dtype != np.dtype(bool):
        raise TypeError(f"{name} must contain booleans; do not silently threshold data")
    if a.shape != (size,):
        raise ValueError(f"{name} must have one entry per surface vertex")
    return a


def _validity(value):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError("reconstruction_valid must be an explicit boolean")
    return bool(value)


def _footprint(values, areas, reconstruction_valid):
    valid = _validity(reconstruction_valid)
    # Validate supplied data even when QC failed, so malformed arrays are visible.
    mask = None if values is None else _mask(values, len(areas), "endpoint footprint")
    if not valid:
        return mask, "source_reconstruction_not_validated"
    if mask is None:
        return None, "missing_endpoint_footprint"
    if areas[mask].sum() <= 0:
        return mask, "empty_or_zero_area_endpoint_footprint"
    return mask, None


def vertex_areas_mm2(vertices_mm, faces):
    """Assign one third of every triangle's area to each of its three vertices.

    This is the barycentric vertex-area convention. Duplicate/degenerate faces
    are rejected; unused vertices receive area zero. No registration is applied.
    """
    vertices = np.asarray(vertices_mm, dtype=float)
    triangles = np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 3:
        raise ValueError("vertices_mm must be an N-by-3 array with N >= 3")
    if not np.isfinite(vertices).all():
        raise ValueError("surface coordinates must be finite")
    if triangles.ndim != 2 or triangles.shape[1:] != (3,) or len(triangles) == 0:
        raise ValueError("faces must be a nonempty M-by-3 array")
    if not np.issubdtype(triangles.dtype, np.integer):
        raise TypeError("triangle indices must be integers")
    if triangles.min() < 0 or triangles.max() >= len(vertices):
        raise ValueError("triangle indices are outside the vertex array")
    ordered = np.sort(triangles, axis=1)
    if len(np.unique(ordered, axis=0)) != len(triangles):
        raise ValueError("duplicate faces would double-count surface area")
    points = vertices[triangles]
    face_areas = np.linalg.norm(
        np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1
    ) / 2.0
    if not np.isfinite(face_areas).all() or np.any(face_areas <= 0):
        raise ValueError("faces must have positive finite area")
    areas = np.zeros(len(vertices), dtype=float)
    np.add.at(areas, triangles.ravel(), np.repeat(face_areas / 3.0, 3))
    return _areas(areas)


def regional_coverage(vertex_areas, footprint, target, *, reconstruction_valid):
    """Return occupied target area / total target area (range 0..1)."""
    areas = _areas(vertex_areas)
    region = _mask(target, len(areas), "target")
    target_area = float(areas[region].sum())
    if target_area <= 0:
        raise ValueError("target must have positive surface area")
    endpoints, reason = _footprint(footprint, areas, reconstruction_valid)
    if reason:
        return Metric.unavailable(reason)
    return Metric(float(areas[endpoints & region].sum() / target_area), "estimable")


def area_weighted_jaccard(
    vertex_areas, pitch_footprint, spatial_footprint, pfc_domain, *,
    pitch_reconstruction_valid, spatial_reconstruction_valid,
):
    """Return shared / union surface area, restricted to the common PFC domain."""
    areas = _areas(vertex_areas)
    domain = _mask(pfc_domain, len(areas), "PFC domain")
    if areas[domain].sum() <= 0:
        raise ValueError("PFC domain must have positive surface area")
    pitch, pitch_reason = _footprint(pitch_footprint, areas, pitch_reconstruction_valid)
    spatial, spatial_reason = _footprint(spatial_footprint, areas, spatial_reconstruction_valid)
    if pitch_reason or spatial_reason:
        reasons = [f"pitch:{pitch_reason}" if pitch_reason else None,
                   f"spatial:{spatial_reason}" if spatial_reason else None]
        return Metric.unavailable(";".join(reason for reason in reasons if reason))
    pitch = pitch & domain
    spatial = spatial & domain
    if areas[pitch].sum() <= 0 or areas[spatial].sum() <= 0:
        return Metric.unavailable("one_or_both_sources_have_no_mapped_PFC_area")
    intersection = float(areas[pitch & spatial].sum())
    union = float(areas[pitch | spatial].sum())
    return Metric(intersection / union, "estimable")


def source_by_target_contrast(pitch_dorsal, pitch_ventral, spatial_dorsal, spatial_ventral):
    """Return (spatial_D - spatial_V) - (pitch_D - pitch_V), in fractions.

    Positive values support a relatively more dorsal distribution for the spatial
    source. This does not require an absolute dorsal/ventral crossover. Multiply
    by 100 for percentage points. All four arguments must be Metric objects.
    """
    measurements = (pitch_dorsal, pitch_ventral, spatial_dorsal, spatial_ventral)
    for metric in measurements:
        if not isinstance(metric, Metric):
            raise TypeError("contrast requires Metric objects, not imputed numbers")
        if metric.status == "estimable":
            if metric.value is None or not np.isfinite(metric.value) or not 0 <= metric.value <= 1:
                raise ValueError("estimable coverage must be finite and between zero and one")
        elif metric.status == "non_estimable":
            if metric.value is not None:
                raise ValueError("non-estimable metrics must have value=None")
        else:
            raise ValueError("unknown metric status")
    if any(metric.status != "estimable" for metric in measurements):
        return Metric.unavailable("one_or_more_regional_coverages_non_estimable")
    pd, pv, sd, sv = [metric.value for metric in measurements]
    return Metric(float((sd - sv) - (pd - pv)), "estimable")


def participant_metrics(
    vertex_areas, pitch_footprint, spatial_footprint, dorsal_target, ventral_target,
    pfc_domain, *, pitch_reconstruction_valid, spatial_reconstruction_valid,
):
    """Return JSON-serializable measurements for one participant/surface.

    Both dorsal and ventral regions must lie within the common PFC search domain
    and must be disjoint. Other PFC territories are allowed and retained in
    Jaccard. Participant identity, radius, hemisphere, sampling/mapping settings,
    mesh identity, and QC provenance belong in the caller's analysis manifest.
    """
    areas = _areas(vertex_areas)
    dorsal = _mask(dorsal_target, len(areas), "dorsal target")
    ventral = _mask(ventral_target, len(areas), "ventral target")
    domain = _mask(pfc_domain, len(areas), "PFC domain")
    if np.any(dorsal & ventral):
        raise ValueError("dorsal and ventral targets must be disjoint")
    if np.any((dorsal | ventral) & ~domain):
        raise ValueError("both frontal targets must lie within the common PFC domain")
    # An empty PFC footprint is a feasibility failure, not biological absence.
    source_inputs = []
    for footprint, valid in [(pitch_footprint, pitch_reconstruction_valid),
                             (spatial_footprint, spatial_reconstruction_valid)]:
        mask, reason = _footprint(footprint, areas, valid)
        if reason is None and areas[mask & domain].sum() <= 0:
            source_inputs.append((mask, valid, "source_has_no_mapped_PFC_area"))
        else:
            source_inputs.append((mask, valid, None))
    measurements = {}
    for source, (footprint, valid, domain_reason) in zip(("pitch", "spatial"), source_inputs):
        for target_name, target in (("dorsal", dorsal), ("ventral", ventral)):
            result = regional_coverage(
                areas, footprint, target, reconstruction_valid=valid
            )
            measurements[f"{source}_{target_name}"] = (
                Metric.unavailable(domain_reason) if domain_reason else result
            )
    contrast = source_by_target_contrast(*(measurements[key] for key in
        ("pitch_dorsal", "pitch_ventral", "spatial_dorsal", "spatial_ventral")))
    overlap = area_weighted_jaccard(
        areas, pitch_footprint, spatial_footprint, domain,
        pitch_reconstruction_valid=pitch_reconstruction_valid,
        spatial_reconstruction_valid=spatial_reconstruction_valid,
    )
    return {
        "units": {"coverage": "fraction", "contrast": "fraction difference",
                  "overlap": "fraction", "surface_area": "mm2"},
        "target_area_mm2": {"dorsal": float(areas[dorsal].sum()),
                            "ventral": float(areas[ventral].sum()),
                            "pfc_domain": float(areas[domain].sum())},
        "coverage": {key: asdict(value) for key, value in measurements.items()},
        "source_by_target_contrast": asdict(contrast),
        "pfc_overlap_jaccard": asdict(overlap),
    }
