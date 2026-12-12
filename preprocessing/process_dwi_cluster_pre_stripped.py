#!/usr/bin/env python3
"""Four-way DWI pipeline for a reviewed pre-stripped anatomical workflow.

This separately named entry point preserves the methods validated in the
clean integrated pilot: all available AP/PA/LR/RL b=0 images are supplied to
TOPUP; all four complete acquisitions are concatenated for EDDY and downstream
diffusion modelling; acquisition parameters come from the JSON sidecars; and
a reviewed native-T1 brain mask is used to create the registration image and
premasked native-space 5TT.

"Pre-stripped" describes the anatomical branch, not the raw T1 file: the T1
may still be skull-on when passed to this program, but ``--brain-mask`` must be
a reviewed mask in the paired T1 voxel array.  The supplied mask is copied,
binarized, and applied only to derived files; neither raw input is modified.

The older anatomy modes remain callable for controlled comparisons, but the
defaults of this entry point are ``four-way`` and ``pre-stripped-rigid``.
Whole-brain tracking defaults to 1,000,000 selected streamlines, 5--250 mm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import shutil
import socket
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence


PIPELINE_VERSION = "2026-11-01-fourway-pre-stripped-masked-n4-v5"
DEFAULT_STREAMLINES = 1_000_000
DEFAULT_MIN_LENGTH_MM = 5.0
DEFAULT_MAX_LENGTH_MM = 250.0
DIRECTIONS = ("AP", "PA", "LR", "RL")
PRE_STRIPPED_MODES = ("pre-stripped-rigid", "provided-mask-rigid")
DWI_BIAS_CORRECTION_MODES = ("none", "post-eddy-masked-n4")
BIDS_PE_VECTORS = {
    "i": (1, 0, 0),
    "i-": (-1, 0, 0),
    "j": (0, 1, 0),
    "j-": (0, -1, 0),
    "k": (0, 0, 1),
    "k-": (0, 0, -1),
}
REQUIRED_COMMANDS = (
    "fslroi",
    "fslmerge",
    "fslmaths",
    "fslstats",
    "fslcpgeom",
    "topup",
    "bet",
    "eddy_quad",
    "mrinfo",
    "mrconvert",
    "maskfilter",
    "standard_space_roi",
    "5ttgen",
    "5ttcheck",
    "5tt2gmwmi",
    "flirt",
    "convert_xfm",
    "epi_reg",
    "applyxfm4D",
    "avscale",
    "mrmath",
    "mrcalc",
    "mrstats",
    "dwi2response",
    "dwi2fod",
    "tckgen",
    "tckstats",
    "tckmap",
    "overlay",
    "slicer",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_file_provenance(path: Path) -> dict[str, str | int]:
    resolved = path.resolve(strict=True)
    stat = resolved.stat()
    return {
        "linked_path": str(path),
        "resolved_source": str(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": sha256_file(resolved),
    }


def code_provenance(anatomy_mode: str) -> dict[str, dict[str, str | None]]:
    script_dir = Path(__file__).resolve().parent
    if anatomy_mode == "ants-bbr":
        launcher = "run_subject_ants.sh"
    elif anatomy_mode in PRE_STRIPPED_MODES:
        launcher = "run_fourway_pre_stripped.sh"
    else:
        launcher = "run_subject.sh"
    organizer = (
        "organize_fourway_inputs.py"
        if anatomy_mode in PRE_STRIPPED_MODES
        else "BIDS_organizer_cluster.py"
    )
    provenance: dict[str, dict[str, str | None]] = {}
    for filename in (
        organizer,
        Path(__file__).name,
        launcher,
    ):
        path = script_dir / filename
        provenance[filename] = {
            "path": str(path),
            "sha256": sha256_file(path) if path.is_file() else None,
        }
    return provenance


def software_provenance(
    eddy_command: str,
    anatomy_mode: str,
    dwi_bias_correction: str,
) -> dict[str, object]:
    tools: dict[str, dict[str, str | None]] = {}
    commands = [
        eddy_command,
        "eddy_quad",
        "topup",
        "bet",
        "flirt",
        "epi_reg",
        "mrinfo",
        "5ttgen",
        "dwi2fod",
        "tckgen",
    ]
    if anatomy_mode == "ants-bbr":
        commands.extend(("antsBrainExtraction.sh", "ImageMath"))
    if dwi_bias_correction == "post-eddy-masked-n4":
        commands.append("N4BiasFieldCorrection")
    for command in commands:
        resolved = shutil.which(command)
        path = Path(resolved).resolve() if resolved else None
        tools[command] = {
            "path": str(path) if path else None,
            "sha256": sha256_file(path) if path and path.is_file() else None,
        }
    return {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "fsldir": os.environ.get("FSLDIR"),
        "tools": tools,
    }


class CommandRunner:
    """Run commands fail-fast while preserving commands, stdout, and stderr."""

    def __init__(self, log_dir: Path) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        self.command_log = log_dir / "commands.txt"
        self.stdout_log = log_dir / "stdout.log"
        self.stderr_log = log_dir / "stderr.log"
        for path in (self.command_log, self.stdout_log, self.stderr_log):
            path.write_text("")

    @staticmethod
    def _pump(stream, destinations: Iterable) -> None:
        try:
            for line in iter(stream.readline, ""):
                for destination in destinations:
                    destination.write(line)
                    destination.flush()
        finally:
            stream.close()

    def _record_command(self, command: Sequence[os.PathLike | str]) -> str:
        command_text = shlex.join(str(part) for part in command)
        print(f"\n+ {command_text}", flush=True)
        with self.command_log.open("a") as handle:
            handle.write(command_text + "\n")
        return command_text

    def run(
        self,
        command: Sequence[os.PathLike | str],
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        command_text = self._record_command(command)
        with self.stdout_log.open("a") as stdout_log, self.stderr_log.open("a") as stderr_log:
            stdout_log.write(f"\n===== {command_text} =====\n")
            stderr_log.write(f"\n===== {command_text} =====\n")
            process = subprocess.Popen(
                [str(part) for part in command],
                cwd=str(cwd) if cwd else None,
                env=dict(env) if env else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            assert process.stderr is not None
            stdout_thread = threading.Thread(
                target=self._pump,
                args=(process.stdout, (sys.stdout, stdout_log)),
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=self._pump,
                args=(process.stderr, (sys.stderr, stderr_log)),
                daemon=True,
            )
            stdout_thread.start()
            stderr_thread.start()
            return_code = process.wait()
            stdout_thread.join()
            stderr_thread.join()
        if return_code:
            raise subprocess.CalledProcessError(return_code, command)

    def capture(
        self,
        command: Sequence[os.PathLike | str],
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> str:
        command_text = self._record_command(command)
        completed = subprocess.run(
            [str(part) for part in command],
            cwd=str(cwd) if cwd else None,
            env=dict(env) if env else None,
            text=True,
            capture_output=True,
        )
        if completed.stdout:
            print(completed.stdout, end="", flush=True)
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr, flush=True)
        with self.stdout_log.open("a") as stdout_log:
            stdout_log.write(f"\n===== {command_text} =====\n{completed.stdout}")
        with self.stderr_log.open("a") as stderr_log:
            stderr_log.write(f"\n===== {command_text} =====\n{completed.stderr}")
        if completed.returncode:
            raise subprocess.CalledProcessError(
                completed.returncode,
                command,
                output=completed.stdout,
                stderr=completed.stderr,
            )
        return completed.stdout.strip()


def require_commands(
    eddy_command: str,
    anatomy_mode: str,
    ants_home: Path | None,
    dwi_bias_correction: str,
) -> None:
    required = list(REQUIRED_COMMANDS) + [eddy_command]
    search_path = os.environ.get("PATH", "")
    if anatomy_mode == "ants-bbr":
        if not ants_home:
            raise ValueError("--ants-home is required for --anatomy-mode ants-bbr")
        ants_bin = ants_home.expanduser().resolve() / "bin"
        if not ants_bin.is_dir():
            raise FileNotFoundError(f"ANTs bin directory does not exist: {ants_bin}")
        search_path = f"{ants_bin}{os.pathsep}{search_path}"
        required.extend(("antsBrainExtraction.sh", "ImageMath"))
    if dwi_bias_correction == "post-eddy-masked-n4":
        required.extend(("N4BiasFieldCorrection", "pngappend"))
    missing = [command for command in required if not shutil.which(command, path=search_path)]
    if missing:
        raise RuntimeError("Required commands are unavailable: " + ", ".join(missing))


def dwi_inputs(dwi_dir: Path) -> dict[str, dict[str, Path]]:
    inputs: dict[str, dict[str, Path]] = {}
    missing: list[str] = []
    for direction in DIRECTIONS:
        inputs[direction] = {}
        for extension in ("nii.gz", "bval", "bvec", "json"):
            path = dwi_dir / f"dwi_{direction}.{extension}"
            inputs[direction][extension] = path
            if not path.is_file():
                missing.append(str(path))
    if missing:
        raise FileNotFoundError("Missing DWI inputs:\n  " + "\n  ".join(missing))
    return inputs


def acquisition_parameters(
    inputs: dict[str, dict[str, Path]],
    readout_time_override: float | None,
) -> dict[str, tuple[tuple[int, int, int], float]]:
    """Load TOPUP vectors and readout times from the BIDS sidecars.

    FSL acquisition vectors use the same i/j/k image axes encoded by the BIDS
    ``PhaseEncodingDirection`` field. Direction labels in filenames are not
    trusted as a substitute for the JSON metadata.
    """
    parameters: dict[str, tuple[tuple[int, int, int], float]] = {}
    for direction in DIRECTIONS:
        metadata_path = inputs[direction]["json"]
        try:
            metadata = json.loads(metadata_path.read_text())
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON sidecar: {metadata_path}") from error

        bids_direction = metadata.get("PhaseEncodingDirection")
        if bids_direction not in BIDS_PE_VECTORS:
            raise ValueError(
                f"{metadata_path}: unsupported or missing PhaseEncodingDirection "
                f"{bids_direction!r}"
            )
        readout_value = (
            readout_time_override
            if readout_time_override is not None
            else metadata.get("TotalReadoutTime")
        )
        if not isinstance(readout_value, (int, float)) or readout_value <= 0:
            raise ValueError(
                f"{metadata_path}: TotalReadoutTime must be a positive number"
            )
        parameters[direction] = (
            BIDS_PE_VECTORS[bids_direction],
            float(readout_value),
        )

    for first, second in (("AP", "PA"), ("LR", "RL")):
        first_vector = parameters[first][0]
        second_vector = parameters[second][0]
        if first_vector != tuple(-value for value in second_vector):
            raise ValueError(
                f"{first}/{second} JSON phase-encoding vectors are not opposites: "
                f"{first_vector} versus {second_vector}"
            )
    if tuple(abs(value) for value in parameters["AP"][0]) == tuple(
        abs(value) for value in parameters["LR"][0]
    ):
        raise ValueError("AP/PA and LR/RL JSON vectors unexpectedly use the same image axis")
    return parameters


def validate_gradients(inputs: dict[str, dict[str, Path]], runner: CommandRunner | None) -> dict[str, int]:
    volume_counts: dict[str, int] = {}
    for direction in DIRECTIONS:
        image = inputs[direction]["nii.gz"]
        if runner:
            size_text = runner.capture(["mrinfo", "-size", image])
        else:
            size_text = subprocess.run(
                ["mrinfo", "-size", image],
                text=True,
                capture_output=True,
                check=True,
            ).stdout.strip()
        dimensions = [int(value) for value in size_text.split()]
        n_volumes = dimensions[3] if len(dimensions) > 3 else 1
        bvals = inputs[direction]["bval"].read_text().split()
        bvecs = inputs[direction]["bvec"].read_text().split()
        if len(bvals) != n_volumes:
            raise ValueError(
                f"{direction}: {n_volumes} image volumes but {len(bvals)} b-values"
            )
        if len(bvecs) != 3 * n_volumes:
            raise ValueError(
                f"{direction}: expected {3 * n_volumes} b-vector values, found {len(bvecs)}"
            )
        if float(bvals[0]) > 100:
            raise ValueError(
                f"{direction}: first volume is not a b=0 image; refusing first-volume TOPUP extraction"
            )
        volume_counts[direction] = n_volumes
    return volume_counts


def refuse_nonclean_output(dwi_dir: Path) -> None:
    derivatives = (
        dwi_dir / "merged_b0.nii.gz",
        dwi_dir / "topup_b0_fieldcoef.nii.gz",
        dwi_dir / "eddy_unwarped_images.nii.gz",
        dwi_dir / "wm_fod.mif",
        dwi_dir / "act_anatomy",
        dwi_dir / "sample_connectome_1M.tck",
        dwi_dir / "run_provenance.json",
        dwi_dir / "pipeline_complete.json",
    )
    existing = [str(path) for path in derivatives if path.exists()]
    existing.extend(str(path) for path in dwi_dir.glob("sample_connectome_*.tck"))
    if existing:
        raise RuntimeError(
            "Clean-run safeguard: derivative outputs already exist. Use a new subject/run folder.\n  "
            + "\n  ".join(existing)
        )


def extract_and_merge_b0(
    inputs: dict[str, dict[str, Path]],
    dwi_dir: Path,
    runner: CommandRunner,
    *,
    all_available: bool,
) -> tuple[Path, dict[str, list[int]]]:
    b0_images: list[Path] = []
    b0_indices: dict[str, list[int]] = {}
    for direction in DIRECTIONS:
        bvals = [float(value) for value in inputs[direction]["bval"].read_text().split()]
        indices = (
            [index for index, value in enumerate(bvals) if value <= 100]
            if all_available
            else [0]
        )
        if not indices:
            raise ValueError(f"{direction}: no b=0 volumes found")
        b0_indices[direction] = indices
        for index in indices:
            output = dwi_dir / f"{direction.lower()}_b0_{index:03d}.nii.gz"
            runner.run(
                ["fslroi", inputs[direction]["nii.gz"], output, str(index), "1"]
            )
            b0_images.append(output)
    merged = dwi_dir / "merged_b0.nii.gz"
    runner.run(["fslmerge", "-t", merged, *b0_images])
    return merged, b0_indices


def write_fourway_gradients(
    inputs: dict[str, dict[str, Path]],
    bvals_path: Path,
    bvecs_path: Path,
) -> int:
    """Concatenate FSL gradient tables in explicit AP, PA, LR, RL order."""
    all_bvals: list[str] = []
    all_bvec_rows: list[list[str]] = [[], [], []]
    for direction in DIRECTIONS:
        bvals = inputs[direction]["bval"].read_text().split()
        rows = [
            line.split()
            for line in inputs[direction]["bvec"].read_text().splitlines()
            if line.strip()
        ]
        if len(rows) != 3 or any(len(row) != len(bvals) for row in rows):
            raise ValueError(f"{direction}: malformed FSL gradient table")
        all_bvals.extend(bvals)
        for row_index in range(3):
            all_bvec_rows[row_index].extend(rows[row_index])
    bvals_path.write_text(" ".join(all_bvals) + "\n")
    bvecs_path.write_text(
        "".join(" ".join(row) + "\n" for row in all_bvec_rows)
    )
    return len(all_bvals)


def validate_fourway_spatial_geometry(
    inputs: dict[str, dict[str, Path]],
    runner: CommandRunner,
    tolerance_mm: float = 1e-4,
) -> None:
    """Reject real cross-direction geometry differences, allowing header roundoff."""
    geometries: dict[str, tuple[list[int], list[float], list[float]]] = {}
    for direction in DIRECTIONS:
        image = inputs[direction]["nii.gz"]
        size = [int(value) for value in runner.capture(["mrinfo", "-size", image]).split()]
        spacing = [
            float(value)
            for value in runner.capture(["mrinfo", "-spacing", image]).split()
        ]
        transform = [
            float(value)
            for value in runner.capture(["mrinfo", "-transform", image]).split()
        ]
        if len(size) < 3 or len(spacing) < 3 or len(transform) != 16:
            raise ValueError(f"{direction}: incomplete spatial geometry")
        geometries[direction] = (size, spacing, transform)
    ref_size, ref_spacing, ref_transform = geometries["AP"]
    for direction in DIRECTIONS[1:]:
        size, spacing, transform = geometries[direction]
        if size[:3] != ref_size[:3]:
            raise ValueError(f"{direction}: spatial matrix differs from AP")
        if any(
            not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
            for a, b in zip(spacing[:3], ref_spacing[:3])
        ):
            raise ValueError(f"{direction}: voxel spacing differs from AP")
        if any(
            not math.isclose(a, b, rel_tol=0.0, abs_tol=tolerance_mm)
            for a, b in zip(transform, ref_transform)
        ):
            raise ValueError(
                f"{direction}: spatial transform differs from AP by more than "
                f"{tolerance_mm:g} mm"
            )


def prepare_eddy_inputs(
    inputs: dict[str, dict[str, Path]],
    dwi_dir: Path,
    volume_counts: dict[str, int],
    b0_indices: dict[str, list[int]],
    parameters: dict[str, tuple[tuple[int, int, int], float]],
    dwi_mode: str,
    runner: CommandRunner,
) -> tuple[Path, Path, Path, Path, Path]:
    """Create EDDY inputs and matching TOPUP acquisition/index tables."""
    acqparams = dwi_dir / "acqparams.txt"
    row_by_direction: dict[str, int] = {}
    rows: list[str] = []
    for direction in DIRECTIONS:
        row_by_direction[direction] = len(rows) + 1
        vector, readout = parameters[direction]
        row = f"{vector[0]} {vector[1]} {vector[2]} {readout:.9f}"
        rows.extend(row for _ in b0_indices[direction])
    acqparams.write_text("\n".join(rows) + "\n")

    index = dwi_dir / "index.txt"
    if dwi_mode == "ap-only":
        image = inputs["AP"]["nii.gz"]
        bvals = inputs["AP"]["bval"]
        bvecs = inputs["AP"]["bvec"]
        index_values = [row_by_direction["AP"]] * volume_counts["AP"]
    else:
        validate_fourway_spatial_geometry(inputs, runner)
        image = dwi_dir / "dwi_four_direction.nii.gz"
        runner.run(
            ["fslmerge", "-t", image]
            + [inputs[direction]["nii.gz"] for direction in DIRECTIONS]
        )
        bvals = dwi_dir / "dwi_four_direction.bval"
        bvecs = dwi_dir / "dwi_four_direction.bvec"
        combined_count = write_fourway_gradients(inputs, bvals, bvecs)
        expected_count = sum(volume_counts.values())
        if combined_count != expected_count:
            raise RuntimeError(
                f"Combined gradients contain {combined_count} volumes; "
                f"expected {expected_count}"
            )
        index_values = [
            row_by_direction[direction]
            for direction in DIRECTIONS
            for _ in range(volume_counts[direction])
        ]
    index.write_text(" ".join(str(value) for value in index_values) + "\n")
    return image, bvals, bvecs, acqparams, index


def run_topup(
    merged_b0: Path,
    dwi_dir: Path,
    acqparams: Path,
    topup_config: Path,
    runner: CommandRunner,
) -> tuple[Path, Path, Path, Path]:
    topup_base = dwi_dir / "topup_b0"
    topup_iout = dwi_dir / "topup_b0_iout"
    runner.run(
        [
            "topup",
            f"--imain={merged_b0}",
            f"--datain={acqparams}",
            f"--config={topup_config}",
            f"--out={topup_base}",
            f"--fout={dwi_dir / 'topup_b0_fout'}",
            f"--iout={topup_iout}",
            "--verbose",
        ]
    )
    topup_mean = dwi_dir / "topup_b0_iout_mean.nii.gz"
    runner.run(["fslmaths", f"{topup_iout}.nii.gz", "-Tmean", topup_mean])
    dwi_brain = dwi_dir / "hifi_nodif_brain.nii.gz"
    runner.run(["bet", topup_mean, dwi_brain, "-m", "-f", "0.2"])
    dwi_mask = dwi_dir / "hifi_nodif_brain_mask.nii.gz"
    return topup_base, topup_mean, dwi_brain, dwi_mask


def resolve_topup_config(value: str, fsldir: Path) -> Path:
    """Resolve a TOPUP configuration using FSL's documented search order."""
    requested = Path(value).expanduser()
    candidates: list[Path] = []
    if requested.is_absolute() or requested.parent != Path("."):
        candidates.append(requested)
    else:
        names = [requested]
        if requested.suffix != ".cnf":
            names.append(Path(f"{requested}.cnf"))
        candidates.extend(Path.cwd() / name for name in names)
        candidates.extend(fsldir / "etc" / "flirtsch" / name for name in names)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve(strict=True)
    raise FileNotFoundError(
        "TOPUP configuration was not found. Checked:\n  "
        + "\n  ".join(str(candidate) for candidate in candidates)
    )


def build_eddy_command(
    inputs: dict[str, dict[str, Path]],
    topup_base: Path,
    dwi_mask: Path,
    acqparams: Path,
    index: Path,
    output_base: Path,
    eddy_command: str,
    replace_outliers: bool,
    image: Path | None = None,
    bvecs: Path | None = None,
    bvals: Path | None = None,
) -> list[os.PathLike | str]:
    image = image or inputs["AP"]["nii.gz"]
    bvecs = bvecs or inputs["AP"]["bvec"]
    bvals = bvals or inputs["AP"]["bval"]
    command: list[os.PathLike | str] = [
        eddy_command,
        f"--imain={image}",
        f"--mask={dwi_mask}",
        f"--acqp={acqparams}",
        f"--index={index}",
        f"--bvecs={bvecs}",
        f"--bvals={bvals}",
        f"--topup={topup_base}",
        f"--out={output_base}",
        "--data_is_shelled",
        "--cnr_maps",
        "--residuals",
    ]
    if replace_outliers:
        command.append("--repol")
    command.append("--verbose")
    return command


def run_eddy(
    inputs: dict[str, dict[str, Path]],
    dwi_dir: Path,
    topup_base: Path,
    dwi_mask: Path,
    acqparams: Path,
    index: Path,
    eddy_command: str,
    replace_outliers: bool,
    runner: CommandRunner,
    image: Path | None = None,
    bvecs: Path | None = None,
    bvals: Path | None = None,
) -> tuple[Path, Path]:
    output_base = dwi_dir / "eddy_unwarped_images"
    runner.run(
        build_eddy_command(
            inputs,
            topup_base,
            dwi_mask,
            acqparams,
            index,
            output_base,
            eddy_command,
            replace_outliers,
            image,
            bvecs,
            bvals,
        )
    )
    corrected = dwi_dir / "eddy_unwarped_images.nii.gz"
    rotated_bvecs = dwi_dir / "eddy_unwarped_images.eddy_rotated_bvecs"
    expected_qc_outputs = (
        dwi_dir / "eddy_unwarped_images.eddy_cnr_maps.nii.gz",
        dwi_dir / "eddy_unwarped_images.eddy_residuals.nii.gz",
        dwi_dir / "eddy_unwarped_images.eddy_outlier_map",
        dwi_dir / "eddy_unwarped_images.eddy_outlier_report",
    )
    missing = [
        str(path)
        for path in (corrected, rotated_bvecs, *expected_qc_outputs)
        if not path.is_file()
    ]
    if missing:
        raise RuntimeError(
            "EDDY returned without required corrected/QC outputs:\n  "
            + "\n  ".join(missing)
        )
    return corrected, rotated_bvecs


def build_eddy_quad_command(
    dwi_dir: Path,
    index: Path,
    acqparams: Path,
    dwi_mask: Path,
    bvals: Path,
    rotated_bvecs: Path,
) -> list[os.PathLike | str]:
    output_base = dwi_dir / "eddy_unwarped_images"
    qc_dir = dwi_dir / "eddy_unwarped_images.qc"
    return [
        "eddy_quad",
        output_base,
        "-idx",
        index,
        "-par",
        acqparams,
        "-m",
        dwi_mask,
        "-b",
        bvals,
        "-g",
        rotated_bvecs,
        "-f",
        dwi_dir / "topup_b0_fout.nii.gz",
        "-o",
        qc_dir,
    ]


def validate_eddy_quad_outputs(qc_dir: Path) -> None:
    missing = [
        str(path)
        for path in (qc_dir / "qc.json", qc_dir / "qc.pdf")
        if not path.is_file()
    ]
    if missing:
        raise RuntimeError(
            "EDDY QUAD returned without required QC outputs:\n  "
            + "\n  ".join(missing)
        )
    try:
        qc = json.loads((qc_dir / "qc.json").read_text())
    except json.JSONDecodeError as error:
        raise RuntimeError(f"EDDY QUAD wrote invalid JSON: {qc_dir / 'qc.json'}") from error
    unavailable = [
        name
        for name, key in (("CNR maps", "qc_cnr_flag"), ("residuals", "qc_rss_flag"))
        if qc.get(key) is not True
    ]
    if unavailable:
        raise RuntimeError(
            "EDDY QUAD did not ingest required QC inputs: " + ", ".join(unavailable)
        )


def run_eddy_quad(
    dwi_dir: Path,
    index: Path,
    acqparams: Path,
    dwi_mask: Path,
    bvals: Path,
    rotated_bvecs: Path,
    runner: CommandRunner,
) -> Path:
    qc_dir = dwi_dir / "eddy_unwarped_images.qc"
    runner.run(
        build_eddy_quad_command(
            dwi_dir,
            index,
            acqparams,
            dwi_mask,
            bvals,
            rotated_bvecs,
        )
    )
    validate_eddy_quad_outputs(qc_dir)
    return qc_dir


def build_final_eddy_reference(
    corrected_dwi: Path,
    ap_bvals: Path,
    dwi_dir: Path,
    runner: CommandRunner,
) -> tuple[Path, Path, Path, list[int]]:
    """Create the downstream reference and mask from final corrected AP b=0s."""
    bvals = [float(value) for value in ap_bvals.read_text().split()]
    b0_indices = [index for index, value in enumerate(bvals) if value <= 100]
    if not b0_indices:
        raise ValueError(f"No AP b=0 volumes found in {ap_bvals}")

    b0_images: list[Path] = []
    for index in b0_indices:
        output = dwi_dir / f"eddy_b0_{index:03d}.nii.gz"
        runner.run(["fslroi", corrected_dwi, output, str(index), "1"])
        b0_images.append(output)

    merged_b0 = dwi_dir / "eddy_b0s.nii.gz"
    runner.run(["fslmerge", "-t", merged_b0, *b0_images])
    mean_b0 = dwi_dir / "eddy_mean_b0.nii.gz"
    runner.run(["fslmaths", merged_b0, "-Tmean", mean_b0])

    brain = dwi_dir / "eddy_mean_b0_brain.nii.gz"
    runner.run(["bet", mean_b0, brain, "-m", "-f", "0.2"])
    mask = dwi_dir / "eddy_mean_b0_brain_mask.nii.gz"
    if not brain.is_file() or not mask.is_file():
        raise RuntimeError("Final eddy-derived b=0 brain image or mask was not created")
    return mean_b0, brain, mask, b0_indices


def apply_post_eddy_masked_n4_to_dwi(
    corrected_dwi: Path,
    mean_b0: Path,
    b0_indices: Sequence[int],
    dwi_mask: Path,
    dwi_dir: Path,
    runner: CommandRunner,
) -> tuple[Path, Path, Path, Path]:
    """Estimate one N4 field from the mean b=0 and apply it to every volume."""
    positive_mean = dwi_dir / "eddy_mean_b0_n4_input_positive.nii.gz"
    raw_bias = dwi_dir / "eddy_n4_bias_field_raw.nii.gz"
    bias = dwi_dir / "eddy_n4_bias_field_normalized.nii.gz"
    n4_mean_direct = dwi_dir / "eddy_mean_b0_n4_direct.nii.gz"
    n4_dwi = dwi_dir / "eddy_unwarped_images_n4.nii.gz"

    runner.run(["fslmaths", mean_b0, "-thr", "0.0001", positive_mean])
    runner.run(
        [
            "N4BiasFieldCorrection",
            "-d", "3",
            "-i", positive_mean,
            "-x", dwi_mask,
            "-r", "1",
            "-b", "[150,3]",
            "-c", "[300x200x200x50,1e-7]",
            "-o", f"[{n4_mean_direct},{raw_bias}]",
        ]
    )
    field_median_text = runner.capture(
        ["fslstats", raw_bias, "-k", dwi_mask, "-P", "50"]
    )
    field_median = float(field_median_text.split()[-1])
    if not math.isfinite(field_median) or field_median <= 0:
        raise RuntimeError(f"Invalid N4 bias-field median: {field_median}")
    runner.run(["fslmaths", raw_bias, "-div", str(field_median), bias])
    runner.run(["mrcalc", corrected_dwi, bias, "-div", n4_dwi])

    n4_b0_images: list[Path] = []
    for index in b0_indices:
        output = dwi_dir / f"eddy_n4_b0_{index:03d}.nii.gz"
        runner.run(["fslroi", n4_dwi, output, str(index), "1"])
        n4_b0_images.append(output)
    n4_b0s = dwi_dir / "eddy_n4_b0s.nii.gz"
    runner.run(["fslmerge", "-t", n4_b0s, *n4_b0_images])
    n4_mean = dwi_dir / "eddy_n4_mean_b0.nii.gz"
    runner.run(["fslmaths", n4_b0s, "-Tmean", n4_mean])

    before_median = float(
        runner.capture(["fslstats", mean_b0, "-k", dwi_mask, "-P", "50"]).split()[-1]
    )
    after_median = float(
        runner.capture(["fslstats", n4_mean, "-k", dwi_mask, "-P", "50"]).split()[-1]
    )
    if min(before_median, after_median) <= 0:
        raise RuntimeError("N4 QC medians must be positive")
    before_qc = dwi_dir / "qc_eddy_mean_b0_median_normalized.nii.gz"
    after_qc = dwi_dir / "qc_eddy_n4_mean_b0_median_normalized.nii.gz"
    runner.run(["fslmaths", mean_b0, "-div", str(before_median), "-mas", dwi_mask, before_qc])
    runner.run(["fslmaths", n4_mean, "-div", str(after_median), "-mas", dwi_mask, after_qc])
    before_png = dwi_dir / "qc_n4_before_orthogonal.png"
    after_png = dwi_dir / "qc_n4_after_orthogonal.png"
    bias_png = dwi_dir / "qc_n4_bias_field_orthogonal.png"
    runner.run(["slicer", before_qc, "-L", "-i", "0", "2", "-a", before_png])
    runner.run(["slicer", after_qc, "-L", "-i", "0", "2", "-a", after_png])
    field_limits = runner.capture(
        ["fslstats", bias, "-k", dwi_mask, "-P", "2", "-P", "98"]
    ).split()
    if len(field_limits) < 2:
        raise RuntimeError("Could not determine N4 bias-field display limits")
    runner.run(
        ["slicer", bias, "-L", "-i", field_limits[-2], field_limits[-1], "-a", bias_png]
    )
    qc_panel = dwi_dir / "qc_n4_before_after_bias_orthogonal.png"
    runner.run(["pngappend", before_png, "+", after_png, "+", bias_png, qc_panel])
    return n4_dwi, n4_mean, bias, qc_panel


def prepare_native_rigid_act(
    anat: Path,
    dwi_brain: Path,
    dwi_mask: Path,
    dwi_dir: Path,
    threads: int,
    runner: CommandRunner,
) -> tuple[Path, Path, Path, float]:
    act_dir = dwi_dir / "act_anatomy"
    act_dir.mkdir()
    native_t1 = act_dir / "t1_native_fullgrid.nii"
    runner.run(["mrconvert", anat, native_t1, "-strides", "-1,+2,+3"])

    fsldir = Path(os.environ.get("FSLDIR", ""))
    standard_mask = fsldir / "data/standard/MNI152_T1_1mm_brain_mask_dil.nii.gz"
    if not standard_mask.is_file():
        raise FileNotFoundError(f"FSL standard mask not found: {standard_mask}")
    dilated_mask = act_dir / "mni_mask_dilated.nii"
    runner.run(["maskfilter", standard_mask, "dilate", dilated_mask, "-npass", "4"])
    pre_bet = act_dir / "t1_native_preBET.nii.gz"
    runner.run(
        [
            "standard_space_roi",
            native_t1,
            pre_bet,
            "-maskMASK",
            dilated_mask,
            "-roiFOV",
        ]
    )
    native_brain = act_dir / "t1_native_brain.nii.gz"
    runner.run(["bet", pre_bet, native_brain, "-f", "0.15", "-R"])

    native_5tt = act_dir / "5tt_native_fullgrid.mif"
    scratch = act_dir / "scratch"
    scratch.mkdir()
    runner.run(
        [
            "5ttgen",
            "fsl",
            native_t1,
            native_5tt,
            "-nocrop",
            "-scratch",
            scratch,
            "-nthreads",
            str(threads),
        ]
    )
    runner.run(["5ttcheck", native_5tt])

    header_matrix = act_dir / "t1_to_dwi_header.mat"
    header_t1 = act_dir / "t1_header_in_dwi.nii.gz"
    runner.run(
        [
            "flirt",
            "-in",
            native_brain,
            "-ref",
            dwi_brain,
            "-usesqform",
            "-applyxfm",
            "-out",
            header_t1,
            "-omat",
            header_matrix,
        ]
    )

    rigid_matrix = act_dir / "t1_to_dwi_header_refined_rigid.mat"
    t1_in_dwi = act_dir / "t1_in_dwi_header_refined_rigid.nii.gz"
    runner.run(
        [
            "flirt",
            "-in",
            native_brain,
            "-ref",
            dwi_brain,
            "-init",
            header_matrix,
            "-omat",
            rigid_matrix,
            "-out",
            t1_in_dwi,
            "-dof",
            "6",
            "-nosearch",
            "-cost",
            "normmi",
        ]
    )
    runner.capture(["avscale", "--allparams", rigid_matrix])

    native_5tt_nii = act_dir / "5tt_native_fullgrid.nii.gz"
    runner.run(["mrconvert", native_5tt, native_5tt_nii])
    raw_5tt = act_dir / "5tt_in_dwi_raw.nii.gz"
    runner.run(
        [
            "applyxfm4D",
            native_5tt_nii,
            dwi_brain,
            raw_5tt,
            rigid_matrix,
            "-singlematrix",
            "-interp",
            "trilinear",
        ]
    )
    tissue_sum = act_dir / "5tt_in_dwi_sum.mif"
    runner.run(["mrmath", raw_5tt, "sum", tissue_sum, "-axis", "3"])
    final_5tt = act_dir / "5tt_in_dwi_normalized.mif"
    runner.run(
        [
            "mrcalc",
            tissue_sum,
            "0.01",
            "-gt",
            raw_5tt,
            tissue_sum,
            "-div",
            "0",
            "-if",
            final_5tt,
        ]
    )
    runner.run(["5ttcheck", final_5tt])
    gmwmi = act_dir / "gmwmi_in_dwi.mif"
    runner.run(["5tt2gmwmi", final_5tt, gmwmi])

    support = act_dir / "5tt_support_in_dwi.mif"
    missing = act_dir / "dwi_mask_outside_5tt.mif"
    runner.run(["mrcalc", tissue_sum, "0.01", "-gt", support])
    runner.run(["mrcalc", dwi_mask, support, "0", "-eq", "-mult", missing])
    missing_text = runner.capture(["mrstats", missing, "-mask", dwi_mask, "-output", "mean"])
    missing_fraction = float(missing_text.split()[-1])

    slicer = shutil.which("slicer")
    if slicer:
        runner.run(
            [
                slicer,
                dwi_brain,
                t1_in_dwi,
                "-s",
                "1",
                "-e",
                "0.15",
                "-t",
                "-S",
                "12",
                "1800",
                act_dir / "registration_qc.png",
            ]
        )
    return final_5tt, gmwmi, t1_in_dwi, missing_fraction


def prepare_provided_mask_rigid_act(
    anat: Path,
    supplied_mask: Path,
    dwi_mean_b0: Path,
    dwi_mask: Path,
    dwi_dir: Path,
    threads: int,
    runner: CommandRunner,
) -> tuple[Path, Path, Path, float, Path]:
    """Build ACT anatomy from a reviewed supplied mask and rigid registration.

    The supplied mask is never modified.  Its voxel array is copied to a
    derived image whose geometry is set from the paired T1, matching the
    successful staged debug branches. Registration uses six degrees of
    freedom only; the native 5TT is resampled once onto the DWI grid.
    """
    act_dir = dwi_dir / "act_anatomy"
    act_dir.mkdir()
    scratch = act_dir / "scratch"
    scratch.mkdir()

    mask_t1_geometry = act_dir / "provided_mask_t1_geometry.nii.gz"
    mask_t1_bin = act_dir / "provided_mask_t1_geometry_bin.nii.gz"
    shutil.copy2(supplied_mask, mask_t1_geometry)
    runner.run(["fslcpgeom", anat, mask_t1_geometry])
    runner.run(["fslmaths", mask_t1_geometry, "-bin", mask_t1_bin])

    masked_t1 = act_dir / "t1_provided_masked.nii.gz"
    runner.run(["fslmaths", anat, "-mas", mask_t1_bin, masked_t1])
    dwi_brain = act_dir / "eddy_all_b0_mean_brain.nii.gz"
    runner.run(["fslmaths", dwi_mean_b0, "-mas", dwi_mask, dwi_brain])

    header_matrix = act_dir / "t1_to_dwi_header.mat"
    header_t1 = act_dir / "t1_header_in_dwi.nii.gz"
    runner.run(
        [
            "flirt",
            "-in",
            masked_t1,
            "-ref",
            dwi_brain,
            "-usesqform",
            "-applyxfm",
            "-omat",
            header_matrix,
            "-out",
            header_t1,
        ]
    )
    rigid_matrix = act_dir / "t1_to_dwi_rigid6.mat"
    t1_in_dwi = act_dir / "anat_in_diffusion_space.nii.gz"
    runner.run(
        [
            "flirt",
            "-in",
            masked_t1,
            "-ref",
            dwi_brain,
            "-init",
            header_matrix,
            "-omat",
            rigid_matrix,
            "-out",
            t1_in_dwi,
            "-dof",
            "6",
            "-nosearch",
            "-cost",
            "normmi",
        ]
    )
    registration_parameters = runner.capture(
        ["avscale", "--allparams", rigid_matrix]
    )
    (act_dir / "registration_parameters.txt").write_text(
        registration_parameters + "\n"
    )

    native_5tt = act_dir / "5tt_native_provided_mask.mif"
    runner.run(
        [
            "5ttgen",
            "fsl",
            masked_t1,
            native_5tt,
            "-premasked",
            "-nocrop",
            "-scratch",
            scratch,
            "-nthreads",
            str(threads),
        ]
    )
    runner.run(["5ttcheck", native_5tt])
    native_5tt_nii = act_dir / "5tt_native_provided_mask.nii.gz"
    runner.run(["mrconvert", native_5tt, native_5tt_nii])

    raw_5tt = act_dir / "5tt_in_dwi_raw.nii.gz"
    runner.run(
        [
            "applyxfm4D",
            native_5tt_nii,
            dwi_brain,
            raw_5tt,
            rigid_matrix,
            "-singlematrix",
            "-interp",
            "trilinear",
        ]
    )
    tissue_sum = act_dir / "5tt_in_dwi_sum.mif"
    runner.run(["mrmath", raw_5tt, "sum", tissue_sum, "-axis", "3"])
    final_5tt = act_dir / "5tt_in_dwi_normalized.mif"
    runner.run(
        [
            "mrcalc",
            tissue_sum,
            "0.01",
            "-gt",
            raw_5tt,
            tissue_sum,
            "-div",
            "0",
            "-if",
            final_5tt,
        ]
    )
    runner.run(["5ttcheck", final_5tt])
    gmwmi = act_dir / "gmwmi_in_dwi.mif"
    runner.run(["5tt2gmwmi", final_5tt, gmwmi])

    support = act_dir / "5tt_support_in_dwi.mif"
    missing = act_dir / "dwi_mask_outside_5tt.mif"
    runner.run(["mrcalc", tissue_sum, "0.01", "-gt", support])
    runner.run(["mrcalc", dwi_mask, support, "0", "-eq", "-mult", missing])
    missing_text = runner.capture(
        ["mrstats", missing, "-mask", dwi_mask, "-output", "mean"]
    )
    missing_fraction = float(missing_text.split()[-1])
    (act_dir / "dwi_mask_outside_5tt_fraction.txt").write_text(
        f"{missing_fraction:.9g}\n"
    )

    gmwmi_nii = act_dir / "gmwmi_in_dwi.nii.gz"
    runner.run(["mrconvert", gmwmi, gmwmi_nii])
    gmwmi_overlay = act_dir / "gmwmi_on_dwi_overlay.nii.gz"
    runner.run(
        ["overlay", "1", "0", dwi_brain, "-a", gmwmi_nii, "0.25", "1", gmwmi_overlay]
    )
    runner.run(
        [
            "slicer",
            dwi_brain,
            t1_in_dwi,
            "-s",
            "1",
            "-e",
            "0.15",
            "-t",
            "-S",
            "12",
            "1800",
            act_dir / "qc_registration_sampled_axial.png",
        ]
    )
    runner.run(
        [
            "slicer",
            gmwmi_overlay,
            "-S",
            "12",
            "1800",
            act_dir / "qc_gmwmi_on_dwi_sampled_axial.png",
        ]
    )
    return final_5tt, gmwmi, t1_in_dwi, missing_fraction, mask_t1_bin


def prepare_ants_bbr_act(
    anat: Path,
    dwi_reference: Path,
    dwi_mask: Path,
    dwi_dir: Path,
    threads: int,
    ants_home: Path,
    ants_template: Path,
    ants_probability_mask: Path,
    runner: CommandRunner,
) -> tuple[Path, Path, Path, float, Path]:
    """Create ACT anatomy from an ANTs mask and an EPI-to-T1 BBR transform.

    ANTs uses its internal bias correction to estimate the brain mask. The
    original native UNI intensities, not the standalone N4 output, are supplied
    to ``5ttgen fsl`` together with that mask.
    """
    act_dir = dwi_dir / "act_anatomy"
    act_dir.mkdir()
    ants_home = ants_home.expanduser().resolve()
    ants_template = ants_template.expanduser().resolve()
    ants_probability_mask = ants_probability_mask.expanduser().resolve()
    for path, description in (
        (ants_template, "ANTs extraction template"),
        (ants_probability_mask, "ANTs brain probability mask"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{description} does not exist: {path}")

    ants_bin = ants_home / "bin"
    ants_env = os.environ.copy()
    ants_env["PATH"] = f"{ants_bin}{os.pathsep}{ants_env.get('PATH', '')}"
    ants_env["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(threads)

    native_t1 = act_dir / "t1_native_fullgrid.nii.gz"
    runner.run(["mrconvert", anat, native_t1, "-strides", "-1,+2,+3"])

    ants_prefix = act_dir / "ants_"
    runner.run(
        [
            ants_bin / "antsBrainExtraction.sh",
            "-d",
            "3",
            "-a",
            native_t1,
            "-e",
            ants_template,
            "-m",
            ants_probability_mask,
            "-c",
            "3x1x2x3",
            "-k",
            "1",
            "-u",
            "0",
            "-o",
            ants_prefix,
        ],
        cwd=act_dir,
        env=ants_env,
    )
    extracted_mask = act_dir / "ants_BrainExtractionMask.nii.gz"
    ants_wm = act_dir / "ants_BrainExtractionWM.nii.gz"
    if not extracted_mask.is_file() or not ants_wm.is_file():
        raise RuntimeError(
            "ANTs brain extraction returned without its brain mask and WM segmentation"
        )

    largest_mask = act_dir / "ants_brain_mask_largest.nii.gz"
    final_mask = act_dir / "ants_brain_mask_filled.nii.gz"
    runner.run(
        [ants_bin / "ImageMath", "3", largest_mask, "GetLargestComponent", extracted_mask],
        env=ants_env,
    )
    runner.run(
        [ants_bin / "ImageMath", "3", final_mask, "FillHoles", largest_mask, "2"],
        env=ants_env,
    )
    ants_brain = act_dir / "t1_native_ants_brain.nii.gz"
    runner.run(["fslmaths", native_t1, "-mas", final_mask, ants_brain])

    native_5tt = act_dir / "5tt_native_ants_mask.mif"
    scratch = act_dir / "scratch"
    scratch.mkdir()
    runner.run(
        [
            "5ttgen",
            "fsl",
            native_t1,
            native_5tt,
            "-mask",
            final_mask,
            "-nocrop",
            "-nocleanup",
            "-scratch",
            scratch,
            "-nthreads",
            str(threads),
        ]
    )
    runner.run(["5ttcheck", native_5tt])

    epi_to_t1_prefix = act_dir / "dwi_to_t1_bbr"
    runner.run(
        [
            "epi_reg",
            f"--epi={dwi_reference}",
            f"--t1={native_t1}",
            f"--t1brain={ants_brain}",
            f"--wmseg={ants_wm}",
            f"--out={epi_to_t1_prefix}",
        ]
    )
    epi_to_t1_matrix = act_dir / "dwi_to_t1_bbr.mat"
    if not epi_to_t1_matrix.is_file():
        raise RuntimeError("epi_reg returned without its EPI-to-T1 matrix")
    t1_to_dwi_matrix = act_dir / "t1_to_dwi_bbr.mat"
    runner.run(
        [
            "convert_xfm",
            "-omat",
            t1_to_dwi_matrix,
            "-inverse",
            epi_to_t1_matrix,
        ]
    )
    runner.capture(["avscale", "--allparams", t1_to_dwi_matrix])

    t1_in_dwi = act_dir / "t1_in_dwi_ants_bbr.nii.gz"
    runner.run(
        [
            "flirt",
            "-in",
            ants_brain,
            "-ref",
            dwi_reference,
            "-applyxfm",
            "-init",
            t1_to_dwi_matrix,
            "-interp",
            "trilinear",
            "-out",
            t1_in_dwi,
        ]
    )

    native_5tt_nii = act_dir / "5tt_native_ants_mask.nii.gz"
    runner.run(["mrconvert", native_5tt, native_5tt_nii])
    raw_5tt = act_dir / "5tt_in_dwi_raw.nii.gz"
    runner.run(
        [
            "applyxfm4D",
            native_5tt_nii,
            dwi_reference,
            raw_5tt,
            t1_to_dwi_matrix,
            "-singlematrix",
            "-interp",
            "trilinear",
        ]
    )
    tissue_sum = act_dir / "5tt_in_dwi_sum.mif"
    runner.run(["mrmath", raw_5tt, "sum", tissue_sum, "-axis", "3"])
    final_5tt = act_dir / "5tt_in_dwi_normalized.mif"
    runner.run(
        [
            "mrcalc",
            tissue_sum,
            "0.01",
            "-gt",
            raw_5tt,
            tissue_sum,
            "-div",
            "0",
            "-if",
            final_5tt,
        ]
    )
    runner.run(["5ttcheck", final_5tt])
    gmwmi = act_dir / "gmwmi_in_dwi.mif"
    runner.run(["5tt2gmwmi", final_5tt, gmwmi])

    support = act_dir / "5tt_support_in_dwi.mif"
    missing = act_dir / "dwi_mask_outside_5tt.mif"
    runner.run(["mrcalc", tissue_sum, "0.01", "-gt", support])
    runner.run(["mrcalc", dwi_mask, support, "0", "-eq", "-mult", missing])
    missing_text = runner.capture(["mrstats", missing, "-mask", dwi_mask, "-output", "mean"])
    missing_fraction = float(missing_text.split()[-1])

    slicer = shutil.which("slicer")
    if slicer:
        runner.run(
            [
                slicer,
                dwi_reference,
                t1_in_dwi,
                "-s",
                "1",
                "-e",
                "0.15",
                "-t",
                "-S",
                "12",
                "1800",
                act_dir / "registration_qc.png",
            ]
        )
    return final_5tt, gmwmi, t1_in_dwi, missing_fraction, final_mask


def model_and_track(
    corrected_dwi: Path,
    rotated_bvecs: Path,
    ap_bval: Path,
    dwi_mask: Path,
    final_5tt: Path,
    gmwmi: Path,
    dwi_dir: Path,
    threads: int,
    streamlines: int,
    runner: CommandRunner,
    min_length_mm: float = DEFAULT_MIN_LENGTH_MM,
    max_length_mm: float = DEFAULT_MAX_LENGTH_MM,
) -> tuple[Path, Path, float, str]:
    validate_tracking_parameters(streamlines, min_length_mm, max_length_mm)
    wm_response = dwi_dir / "wm.txt"
    gm_response = dwi_dir / "gm.txt"
    csf_response = dwi_dir / "csf.txt"
    runner.run(
        [
            "dwi2response",
            "dhollander",
            corrected_dwi,
            wm_response,
            gm_response,
            csf_response,
            "-mask",
            dwi_mask,
            "-fslgrad",
            rotated_bvecs,
            ap_bval,
            "-nthreads",
            str(threads),
        ]
    )
    wm_fod = dwi_dir / "wm_fod.mif"
    runner.run(
        [
            "dwi2fod",
            "msmt_csd",
            corrected_dwi,
            wm_response,
            wm_fod,
            gm_response,
            dwi_dir / "gm.mif",
            csf_response,
            dwi_dir / "csf.mif",
            "-mask",
            dwi_mask,
            "-fslgrad",
            rotated_bvecs,
            ap_bval,
            "-nthreads",
            str(threads),
        ]
    )
    if streamlines % 1_000_000 == 0:
        streamline_label = f"{streamlines // 1_000_000}M"
    elif streamlines % 1_000 == 0:
        streamline_label = f"{streamlines // 1_000}k"
    else:
        streamline_label = str(streamlines)
    tractogram = dwi_dir / f"sample_connectome_{streamline_label}.tck"
    runner.run(
        [
            "tckgen",
            "-act",
            final_5tt,
            "-backtrack",
            "-seed_gmwmi",
            gmwmi,
            "-select",
            str(streamlines),
            "-minlength",
            f"{min_length_mm:g}",
            "-maxlength",
            f"{max_length_mm:g}",
            "-nthreads",
            str(threads),
            wm_fod,
            tractogram,
        ]
    )
    tract_stats = runner.capture(["tckstats", tractogram])
    tdi = dwi_dir / "track_density.mif"
    runner.run(
        [
            "tckmap",
            tractogram,
            tdi,
            "-template",
            dwi_mask,
            "-datatype",
            "UInt32",
        ]
    )
    visited = dwi_dir / "track_visited.mif"
    runner.run(["mrcalc", tdi, "0", "-gt", dwi_mask, "-mult", visited])
    visited_text = runner.capture(["mrstats", visited, "-mask", dwi_mask, "-output", "mean"])
    visited_fraction = float(visited_text.split()[-1])
    return wm_fod, tractogram, visited_fraction, tract_stats


def validate_tracking_parameters(
    streamlines: int, min_length_mm: float, max_length_mm: float
) -> None:
    if streamlines < 1:
        raise ValueError("streamlines must be positive")
    if not (
        math.isfinite(min_length_mm)
        and math.isfinite(max_length_mm)
        and 0 < min_length_mm < max_length_mm
    ):
        raise ValueError("tracking lengths must be finite and 0 < minimum < maximum (mm)")


def tracking_parameters(
    streamlines: int, min_length_mm: float, max_length_mm: float
) -> dict[str, object]:
    """Requested settings, not measured streamline statistics or visual approval."""
    validate_tracking_parameters(streamlines, min_length_mm, max_length_mm)
    return {
        "streamlines_requested": streamlines,
        "minimum_length_mm": min_length_mm,
        "maximum_length_mm": max_length_mm,
        "seed_method": "whole-brain GMWMI",
        "act": True,
        "backtrack": True,
        "algorithm_selection": "MRtrix FOD-compatible default (unchanged)",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Metadata-driven AP+PA+LR+RL DWI processing with a reviewed "
            "native-T1 brain mask."
        )
    )
    parser.add_argument("-i", "--dwi-dir", type=Path, required=True)
    parser.add_argument("-a", "--anat", type=Path, required=True)
    parser.add_argument("--source-subject", required=True)
    parser.add_argument("--source-session", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--streamlines", type=int, default=DEFAULT_STREAMLINES,
        help="Number of selected streamlines, not seed attempts (default: 1000000).",
    )
    parser.add_argument(
        "--min-length-mm", type=float, default=DEFAULT_MIN_LENGTH_MM,
        help="Minimum streamline length in mm (default: 5).",
    )
    parser.add_argument(
        "--max-length-mm", type=float, default=DEFAULT_MAX_LENGTH_MM,
        help="Maximum streamline length in mm (default: 250).",
    )
    parser.add_argument(
        "--dwi-mode",
        choices=("ap-only", "four-way"),
        default="four-way",
        help=(
            "Use AP only for the legacy control, or concatenate AP+PA+LR+RL "
            "for EDDY, FOD, and tractography. Four-way mode uses every b=0 "
            "volume from all four directions for TOPUP; AP-only preserves the "
            "legacy four-first-b0 control. This pre_stripped entry point "
            "defaults to four-way."
        ),
    )
    parser.add_argument(
        "--total-readout-time",
        type=float,
        default=None,
        help="Override every JSON TotalReadoutTime; omit to use each BIDS sidecar.",
    )
    parser.add_argument(
        "--topup-config",
        default="b02b0.cnf",
        help=(
            "TOPUP configuration name or explicit path. The resolved file and "
            "SHA-256 are recorded in pipeline provenance."
        ),
    )
    parser.add_argument("--eddy-command", default="eddy_cuda10.2")
    parser.add_argument(
        "--eddy-repol",
        action="store_true",
        help=(
            "Replace EDDY outlier slices. This changes corrected data and is "
            "therefore remains opt-in. It is disabled by default to preserve "
            "the visually approved integrated pilot settings."
        ),
    )
    parser.add_argument(
        "--anatomy-mode",
        choices=(
            "pre-stripped-rigid",
            "provided-mask-rigid",
            "native-rigid",
            "ants-bbr",
        ),
        default="pre-stripped-rigid",
    )
    parser.add_argument(
        "--brain-mask",
        type=Path,
        help=(
            "Reviewed native-T1 voxel-array mask. Required for "
            "--anatomy-mode pre-stripped-rigid; the supplied file is never modified."
        ),
    )
    parser.add_argument(
        "--dwi-bias-correction",
        choices=DWI_BIAS_CORRECTION_MODES,
        default="none",
        help=(
            "Optional post-EDDY DWI bias correction. post-eddy-masked-n4 "
            "estimates one N4 field from the AP b0 mean using the final "
            "EDDY-derived DWI-space brain "
            "mask (-b [150,3], -c [300x200x200x50,1e-7]) and applies that "
            "same normalized field to every DWI volume."
        ),
    )
    parser.add_argument(
        "--ants-home",
        type=Path,
        help="ANTs installation root containing bin/antsBrainExtraction.sh.",
    )
    parser.add_argument(
        "--ants-template",
        type=Path,
        help="Skull-on extraction template; defaults to FSL MNI152_T1_1mm.",
    )
    parser.add_argument(
        "--ants-probability-mask",
        type=Path,
        help="Extraction probability mask; defaults to FSL's dilated MNI brain mask.",
    )
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--allow-ap-only-provisional",
        action="store_true",
        help="Acknowledge that eddy/FOD use AP only; required for this controlled validation.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tracking_settings = tracking_parameters(
        args.streamlines, args.min_length_mm, args.max_length_mm
    )
    dwi_dir = args.dwi_dir.expanduser().resolve()
    anat_link = args.anat.expanduser().absolute()
    if args.dwi_mode == "ap-only" and not args.allow_ap_only_provisional:
        raise SystemExit(
            "Safety stop: this validation pipeline sends only AP to eddy/FOD. "
            "Re-run with --allow-ap-only-provisional only for the controlled anatomy test."
        )
    if not dwi_dir.is_dir():
        raise FileNotFoundError(f"DWI directory does not exist: {dwi_dir}")
    if not anat_link.is_file():
        raise FileNotFoundError(f"Native T1 does not exist: {anat_link}")
    anat = anat_link.resolve(strict=True)
    brain_mask_link: Path | None = None
    brain_mask: Path | None = None
    if args.anatomy_mode in PRE_STRIPPED_MODES:
        if args.brain_mask is None:
            raise ValueError("--brain-mask is required for pre-stripped anatomy")
        brain_mask_link = args.brain_mask.expanduser().absolute()
        if not brain_mask_link.is_file():
            raise FileNotFoundError(f"Provided brain mask does not exist: {brain_mask_link}")
        brain_mask = brain_mask_link.resolve(strict=True)
    if args.threads < 1 or args.streamlines < 1:
        raise ValueError("threads and streamlines must be positive")
    if args.total_readout_time is not None and args.total_readout_time <= 0:
        raise ValueError("total readout time override must be positive")

    fsldir = Path(os.environ.get("FSLDIR", ""))
    if not fsldir.is_dir():
        raise FileNotFoundError(f"FSLDIR is unset or invalid: {fsldir}")
    topup_config = resolve_topup_config(args.topup_config, fsldir)
    ants_template = args.ants_template or (
        fsldir / "data/standard/MNI152_T1_1mm.nii.gz"
    )
    ants_probability_mask = args.ants_probability_mask or (
        fsldir / "data/standard/MNI152_T1_1mm_brain_mask_dil.nii.gz"
    )
    native_standard_mask = (
        fsldir / "data/standard/MNI152_T1_1mm_brain_mask_dil.nii.gz"
    )
    if args.anatomy_mode == "native-rigid":
        if not native_standard_mask.is_file():
            raise FileNotFoundError(
                f"Native-rigid standard mask is missing: {native_standard_mask}"
            )
    elif args.anatomy_mode == "ants-bbr":
        missing_ants_inputs = [
            str(path)
            for path in (ants_template, ants_probability_mask)
            if not path.is_file()
        ]
        if missing_ants_inputs:
            raise FileNotFoundError(
                "ANTs support images are missing:\n  "
                + "\n  ".join(missing_ants_inputs)
            )
    require_commands(
        args.eddy_command,
        args.anatomy_mode,
        args.ants_home,
        args.dwi_bias_correction,
    )
    inputs = dwi_inputs(dwi_dir)
    parameters = acquisition_parameters(inputs, args.total_readout_time)
    volume_counts = validate_gradients(inputs, runner=None)
    if args.preflight_only:
        provenance = code_provenance(args.anatomy_mode)
        print(f"Preflight OK: {PIPELINE_VERSION}")
        print(f"Source subject: {args.source_subject}")
        print(f"Source session: {args.source_session}")
        print(f"Run folder: {dwi_dir.parent.name}")
        print(f"Native T1 run link: {anat_link}")
        print(f"Resolved native T1 source: {anat}")
        print("Volumes: " + ", ".join(f"{key}={value}" for key, value in volume_counts.items()))
        for direction in DIRECTIONS:
            vector, readout_time = parameters[direction]
            print(
                f"{direction}: TOPUP vector={vector}, "
                f"TotalReadoutTime={readout_time:.7f} s"
            )
            print(
                f"{direction}: resolved image source="
                f"{inputs[direction]['nii.gz'].resolve(strict=True)}"
            )
        print(f"Anatomy mode: {args.anatomy_mode}")
        if args.anatomy_mode == "ants-bbr":
            print(f"ANTs template: {ants_template}")
            print(f"ANTs probability mask: {ants_probability_mask}")
        elif args.anatomy_mode in PRE_STRIPPED_MODES:
            print(f"Reviewed provided mask: {brain_mask}")
        print(
            "Mode: "
            + (
                "PROVISIONAL AP-only eddy/FOD"
                if args.dwi_mode == "ap-only"
                else "FOUR-WAY AP+PA+LR+RL eddy/FOD"
            )
        )
        print(
            "EDDY QC: CNR maps + residuals + EDDY QUAD; "
            f"outlier replacement={'enabled' if args.eddy_repol else 'disabled'}"
        )
        print(f"Post-EDDY DWI bias correction: {args.dwi_bias_correction}")
        print(
            f"Tractography: {args.streamlines:,} selected streamlines; "
            f"{args.min_length_mm:g}-{args.max_length_mm:g} mm; "
            "whole-brain GMWMI seeding, ACT + backtracking"
        )
        print(f"TOPUP configuration: {topup_config}")
        print(f"TOPUP configuration SHA256: {sha256_file(topup_config)}")
        print(
            "Pipeline script SHA256: "
            f"{provenance[Path(__file__).name]['sha256']}"
        )
        return

    refuse_nonclean_output(dwi_dir)
    runner = CommandRunner(dwi_dir / "logs")
    volume_counts = validate_gradients(inputs, runner=runner)
    started = datetime.now(timezone.utc)
    code_snapshot = code_provenance(args.anatomy_mode)
    software_snapshot = software_provenance(
        args.eddy_command,
        args.anatomy_mode,
        args.dwi_bias_correction,
    )
    input_snapshot = {
        "native_t1": input_file_provenance(anat_link),
        "native_t1_brain_mask": (
            input_file_provenance(brain_mask_link)
            if brain_mask_link is not None
            else None
        ),
        "topup_config": input_file_provenance(topup_config),
        "dwi": {
            direction: {
                extension: input_file_provenance(path)
                for extension, path in inputs[direction].items()
            }
            for direction in DIRECTIONS
        },
    }
    sidecar_snapshot = {
        direction: input_snapshot["dwi"][direction]["json"]["sha256"]
        for direction in DIRECTIONS
    }
    run_provenance = {
        "status": "started",
        "pipeline_version": PIPELINE_VERSION,
        "source_subject": args.source_subject,
        "source_session": args.source_session,
        "run_folder": dwi_dir.parent.name,
        "run_directory": str(dwi_dir.parent),
        "dwi_directory": str(dwi_dir),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "compute_host": socket.gethostname(),
        "started_utc": started.isoformat(),
        "dwi_mode": (
            "AP-only provisional"
            if args.dwi_mode == "ap-only"
            else "AP+PA+LR+RL four-way"
        ),
        "anatomy_mode": args.anatomy_mode,
        "dwi_bias_correction_mode": args.dwi_bias_correction,
        "tractography_parameters": tracking_settings,
        "topup_config": input_snapshot["topup_config"],
        "code_provenance": code_snapshot,
        "software_provenance": software_snapshot,
        "input_provenance": input_snapshot,
        "input_sidecar_sha256": sidecar_snapshot,
    }
    (dwi_dir / "run_provenance.json").write_text(
        json.dumps(run_provenance, indent=2) + "\n"
    )
    print("=" * 72)
    print(f"Pipeline: {PIPELINE_VERSION}")
    print(
        "DWI mode: "
        + (
            "PROVISIONAL AP-only eddy and FOD modeling"
            if args.dwi_mode == "ap-only"
            else "FOUR-WAY AP+PA+LR+RL EDDY and FOD modeling"
        )
    )
    print(f"Native T1: {anat}")
    print(f"DWI directory: {dwi_dir}")
    print(f"Anatomy mode: {args.anatomy_mode}")
    print(f"Started UTC: {started.isoformat()}")
    print("=" * 72, flush=True)

    merged_b0, b0_indices_by_direction = extract_and_merge_b0(
        inputs,
        dwi_dir,
        runner,
        all_available=args.dwi_mode == "four-way",
    )
    (
        eddy_image,
        eddy_bvals,
        eddy_bvecs,
        acqparams,
        eddy_index,
    ) = prepare_eddy_inputs(
        inputs,
        dwi_dir,
        volume_counts,
        b0_indices_by_direction,
        parameters,
        args.dwi_mode,
        runner,
    )
    topup_base, _topup_mean, topup_brain, topup_mask = run_topup(
        merged_b0,
        dwi_dir,
        acqparams,
        topup_config,
        runner,
    )
    corrected_dwi, rotated_bvecs = run_eddy(
        inputs,
        dwi_dir,
        topup_base,
        topup_mask,
        acqparams,
        eddy_index,
        args.eddy_command,
        args.eddy_repol,
        runner,
        eddy_image,
        eddy_bvecs,
        eddy_bvals,
    )
    eddy_mean_b0, _eddy_brain, final_dwi_mask, eddy_b0_indices = build_final_eddy_reference(
        corrected_dwi,
        eddy_bvals,
        dwi_dir,
        runner,
    )
    eddy_qc_dir = run_eddy_quad(
        dwi_dir,
        eddy_index,
        acqparams,
        topup_mask,
        eddy_bvals,
        rotated_bvecs,
        runner,
    )
    modeling_dwi = corrected_dwi
    modeling_reference = eddy_mean_b0
    n4_bias_field: Path | None = None
    n4_qc_panel: Path | None = None
    if args.dwi_bias_correction == "post-eddy-masked-n4":
        modeling_dwi, modeling_reference, n4_bias_field, n4_qc_panel = apply_post_eddy_masked_n4_to_dwi(
            corrected_dwi,
            eddy_mean_b0,
            eddy_b0_indices,
            final_dwi_mask,
            dwi_dir,
            runner,
        )
    anatomy_mask: Path | None = None
    if args.anatomy_mode == "ants-bbr":
        assert args.ants_home is not None
        final_5tt, gmwmi, t1_in_dwi, missing_fraction, anatomy_mask = prepare_ants_bbr_act(
            anat,
            modeling_reference,
            final_dwi_mask,
            dwi_dir,
            args.threads,
            args.ants_home,
            ants_template,
            ants_probability_mask,
            runner,
        )
        act_registration_reference = modeling_reference
        registration_method = "epi_reg BBR using final post-EDDY mean b=0"
    elif args.anatomy_mode in PRE_STRIPPED_MODES:
        assert brain_mask is not None
        final_5tt, gmwmi, t1_in_dwi, missing_fraction, anatomy_mask = prepare_provided_mask_rigid_act(
            anat,
            brain_mask,
            modeling_reference,
            final_dwi_mask,
            dwi_dir,
            args.threads,
            runner,
        )
        act_registration_reference = modeling_reference
        registration_method = (
            "provided-mask native T1 to final post-EDDY all-b0 mean; "
            "header initialization plus rigid 6 DOF normmi"
        )
    else:
        final_5tt, gmwmi, t1_in_dwi, missing_fraction = prepare_native_rigid_act(
            anat,
            topup_brain,
            final_dwi_mask,
            dwi_dir,
            args.threads,
            runner,
        )
        act_registration_reference = topup_brain
        registration_method = "native-first header-informed rigid refinement"
    wm_fod, tractogram, visited_fraction, tract_stats = model_and_track(
        modeling_dwi,
        rotated_bvecs,
        eddy_bvals,
        final_dwi_mask,
        final_5tt,
        gmwmi,
        dwi_dir,
        args.threads,
        args.streamlines,
        runner,
        min_length_mm=args.min_length_mm,
        max_length_mm=args.max_length_mm,
    )

    completed = datetime.now(timezone.utc)
    manifest = {
        "status": "complete",
        "pipeline_version": PIPELINE_VERSION,
        "source_subject": args.source_subject,
        "source_session": args.source_session,
        "run_folder": dwi_dir.parent.name,
        "run_directory": str(dwi_dir.parent),
        "dwi_directory": str(dwi_dir),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "compute_host": socket.gethostname(),
        "code_provenance": code_snapshot,
        "software_provenance": software_snapshot,
        "input_provenance": input_snapshot,
        "started_utc": started.isoformat(),
        "completed_utc": completed.isoformat(),
        "dwi_mode": (
            "AP-only provisional"
            if args.dwi_mode == "ap-only"
            else "AP+PA+LR+RL four-way"
        ),
        "anatomy_mode": args.anatomy_mode,
        "registration_method": registration_method,
        "topup_directions": list(DIRECTIONS),
        "topup_b0_indices_by_direction_zero_based": b0_indices_by_direction,
        "topup_config": input_snapshot["topup_config"],
        "eddy_directions": (
            ["AP"] if args.dwi_mode == "ap-only" else list(DIRECTIONS)
        ),
        "topup_parameters": {
            direction: {
                "vector": list(parameters[direction][0]),
                "total_readout_time_seconds": parameters[direction][1],
            }
            for direction in DIRECTIONS
        },
        "total_readout_time_source": (
            "command-line override"
            if args.total_readout_time is not None
            else "BIDS JSON sidecars"
        ),
        "input_sidecar_sha256": sidecar_snapshot,
        "volume_counts": volume_counts,
        "eddy_options": {
            "command": args.eddy_command,
            "cnr_maps": True,
            "residuals": True,
            "replace_outliers": args.eddy_repol,
        },
        "dwi_bias_correction": {
            "mode": args.dwi_bias_correction,
            "stage": "post-EDDY, before registration reference and FOD modeling",
            "estimation_image": (
                "final EDDY all-b0 mean"
                if args.dwi_bias_correction == "post-eddy-masked-n4"
                else None
            ),
            "mask": str(final_dwi_mask),
            "bspline_fitting": (
                "[150,3]"
                if args.dwi_bias_correction == "post-eddy-masked-n4"
                else None
            ),
            "convergence": (
                "[300x200x200x50,1e-7]"
                if args.dwi_bias_correction == "post-eddy-masked-n4"
                else None
            ),
            "bias_field": str(n4_bias_field) if n4_bias_field else None,
            "corrected_dwi": str(modeling_dwi),
            "qc_panel": str(n4_qc_panel) if n4_qc_panel else None,
        },
        "eddy_qc_directory": str(eddy_qc_dir),
        "eddy_input_and_qc_mask": str(topup_mask),
        "eddy_b0_indices_zero_based": eddy_b0_indices,
        "streamlines_requested": args.streamlines,
        "tractography_parameters": tracking_settings,
        "dwi_mask_outside_5tt_fraction": missing_fraction,
        "dwi_mask_visited_by_tracks_fraction": visited_fraction,
        "act_registration_reference": str(act_registration_reference),
        "final_dwi_reference": str(modeling_reference),
        "uncorrected_eddy_mean_b0": str(eddy_mean_b0),
        "final_dwi_mask": str(final_dwi_mask),
        "native_t1_run_link": str(anat_link),
        "native_t1": str(anat),
        "native_t1_brain_mask_input": (
            str(brain_mask) if brain_mask is not None else None
        ),
        "derived_anatomy_mask": str(anatomy_mask) if anatomy_mask else None,
        "t1_in_dwi": str(t1_in_dwi),
        "five_tissue_type_image": str(final_5tt),
        "gmwmi": str(gmwmi),
        "wm_fod": str(wm_fod),
        "tractogram": str(tractogram),
        "tractography_stats": tract_stats,
    }
    (dwi_dir / "pipeline_complete.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (dwi_dir / "mrview_qc_command.txt").write_text(
        f"mrview {shlex.quote(str(t1_in_dwi))} -tractography.load "
        f"{shlex.quote(str(tractogram))}\n"
    )
    print("\nPipeline completed successfully.")
    print(f"5TT missing fraction inside DWI mask: {100 * missing_fraction:.2f}%")
    print(f"DWI-mask voxels visited by tracks: {100 * visited_fraction:.2f}%")
    print(f"Manifest: {dwi_dir / 'pipeline_complete.json'}")


if __name__ == "__main__":
    main()
