import os
import glob
import json
import argparse


# ---------------------------------------------------------------------------
# Magnitude / phase discrimination
# ---------------------------------------------------------------------------
# On this Siemens/CMRR 7T C2P diffusion sequence, dcm2niix writes an IDENTICAL
# ImageType for the magnitude and phase reconstructions of a run
# (e.g. ["ORIGINAL","PRIMARY","DIFFUSION","NONE","MB","ND","MOSAIC"]), so
# ImageType CANNOT be used to tell them apart. The one field that differs is
# SeriesDescription: the phase recon gets a "_Pha" suffix (".._dir38_Pha")
# while the magnitude keeps the bare protocol name (".._dir38"). The filenames
# are built from ProtocolName + series number and carry no phase tag, which is
# why the previous filename/ImageType logic could silently link the phase
# volume for a direction (e.g. LR -> series 40 instead of 39).

def _load_json(path):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read valid JSON metadata: {path}") from error


# Input selection compatibility: 2026-11-02-metadata-sbref
def reference_reason(filename, meta):
    """Exclude explicitly labelled references before magnitude selection."""
    if not isinstance(meta, dict):
        raise ValueError("JSON metadata must be an object: " + filename)
    fields = [("filename", os.path.basename(filename))]
    fields += [(key, meta.get(key, "")) for key in
               ("SeriesDescription", "ProtocolName", "ImageType", "ImageTypeText")]
    for key, value in fields:
        tokens = value if isinstance(value, list) else [value]
        for token in tokens:
            compact = "".join(c for c in str(token).upper() if c.isalnum())
            if "SBREF" in compact or "SINGLEBANDREFERENCE" in compact:
                return key + " identifies SBRef"
    return None


def classify_component(meta):
    """Return 'phase' or 'magnitude' for a dcm2niix JSON sidecar dict."""
    desc = str(meta.get("SeriesDescription", "")).upper()
    itype = [str(x).upper() for x in meta.get("ImageType", [])]

    # Primary, explicit signal: the phase recon's SeriesDescription suffix.
    if "_PHA" in desc or "PHASE" in desc:
        return "phase"
    # Secondary: honor an ImageType phase tag if a future export ever sets one.
    if "P" in itype or any("PHASE" in tok for tok in itype):
        return "phase"
    # Default: magnitude (the magnitude series carries no phase marker at all).
    return "magnitude"


def select_magnitude(raw_diff_dir, direction):
    """
    Return the file-prefix (path minus extension) of the MAGNITUDE diffusion
    series for one phase-encoding direction.

    Fails rather than guessing if it cannot isolate exactly one magnitude
    series or if the metadata label is strongly contradicted by the size /
    series-number ordering.
    """
    json_pattern = os.path.join(raw_diff_dir, f"*_{direction}_*.json")
    candidate_jsons = sorted(glob.glob(json_pattern))

    if not candidate_jsons:
        raise FileNotFoundError(
            f"{direction}: no non-SBREF JSON sidecars found in {raw_diff_dir}"
        )

    candidates = []
    for j in candidate_jsons:
        prefix = j[:-len(".json")]
        nii = prefix + ".nii.gz"
        meta = _load_json(j)
        reason = reference_reason(j, meta)
        if reason:
            print(f"    [SKIP reference] {os.path.basename(j)} ({reason})")
            continue
        candidates.append({
            "prefix": prefix,
            "name": os.path.basename(prefix),
            "klass": classify_component(meta),
            "series": meta.get("SeriesNumber"),
            "desc": meta.get("SeriesDescription", ""),
            "size": os.path.getsize(nii) if os.path.exists(nii) else None,
        })

    # Always show what we found and how each was classified.
    print(f"\n[{direction}] diffusion candidates:")
    for c in candidates:
        size_str = f"{c['size'] / 1e6:8.1f} MB" if c["size"] is not None else "  (no .nii.gz)"
        print(f"    series {str(c['series']):>4}  {c['klass']:<9} {size_str}  {c['name']}")

    mags = [c for c in candidates if c["klass"] == "magnitude"]

    if len(mags) == 0:
        raise RuntimeError(
            f"{direction}: no magnitude series identified; all candidates look like phase"
        )
    if len(mags) > 1:
        raise RuntimeError(
            f"{direction}: {len(mags)} candidates look like magnitude; "
            "cannot disambiguate safely"
        )

    chosen = mags[0]

    # Independent sanity check (does NOT drive the choice): the magnitude is
    # normally both the smaller file and the lower series number of its pair.
    sized = [c for c in candidates if c["size"] is not None]
    seriesed = [c for c in candidates if c["series"] is not None]
    size_ok = len(sized) < 2 or chosen["size"] == min(c["size"] for c in sized)
    series_ok = len(seriesed) < 2 or chosen["series"] == min(c["series"] for c in seriesed)

    if not size_ok and not series_ok:
        raise RuntimeError(
            f"{direction}: the series labelled MAGNITUDE (series {chosen['series']}) "
            "is both the larger file and the higher series number of its pair; "
            "metadata and acquisition order strongly disagree"
        )
    if not (size_ok and series_ok):
        print(f"[WARNING] {direction}: SeriesDescription says series "
              f"{chosen['series']} is magnitude, but the size/series ordering is "
              f"atypical. Proceeding on the metadata label -- worth a manual look.")

    print(f"[DWI]  {direction}: magnitude = series {chosen['series']} "
          f"('{chosen['desc']}')")
    return chosen["prefix"]


def organize_via_symlinks(
    raw_diff_dir,
    raw_anat_dir,
    subject_id,
    output_root,
    dry_run=False,
    raw_anat_file=None,
):
    """
    Creates virtual symbolic links from Erica's date-based directories into Jeddy's
    DTI workspace, building a lightweight BIDS structure without duplicating files.
    """
    raw_diff_dir = os.path.abspath(raw_diff_dir)
    raw_anat_dir = os.path.abspath(raw_anat_dir) if raw_anat_dir else None
    raw_anat_file = os.path.abspath(raw_anat_file) if raw_anat_file else None
    output_root = os.path.abspath(output_root)

    sub_workspace = os.path.join(output_root, subject_id)
    output_dwi_dir = os.path.join(sub_workspace, "dwi")
    output_parent_anat = os.path.join(sub_workspace, "anat")

    print("\n=========================================")
    print(f"Symlinking Subject Workspace: {subject_id}" + ("  [DRY-RUN]" if dry_run else ""))
    print(f"Source DIFF: {raw_diff_dir}")
    print(f"Source ANAT: {raw_anat_dir}")
    print("=========================================")

    # Resolve and validate every source before creating the output tree. A
    # failed dry-run must also fail the real launcher without burning a run ID.
    src_t1 = None
    if raw_anat_file or raw_anat_dir:
        if raw_anat_file:
            if not os.path.isfile(raw_anat_file):
                raise FileNotFoundError(
                    f"Explicit structural input does not exist: {raw_anat_file}"
                )
            if not (
                raw_anat_file.endswith(".nii")
                or raw_anat_file.endswith(".nii.gz")
            ):
                raise ValueError(
                    "Explicit structural input must be a .nii or .nii.gz file: "
                    f"{raw_anat_file}"
                )
            t1_all = [raw_anat_file]
            print(f"[ANAT] Explicit native T1 source: {raw_anat_file}")
        else:
            if not os.path.isdir(raw_anat_dir):
                raise FileNotFoundError(
                    f"Structural source directory does not exist: {raw_anat_dir}"
                )
            t1_all = (glob.glob(os.path.join(raw_anat_dir, "*.nii.gz"))
                      + glob.glob(os.path.join(raw_anat_dir, "*.nii")))
        t1_candidates = []
        for f in t1_all:
            base = os.path.basename(f).upper()
            # Exclude phase reconstructions by filename ...
            if "PHA" in base or base.endswith("_PH.NII.GZ") or base.endswith("_PH.NII"):
                continue
            # ... and by sidecar SeriesDescription when a JSON is present.
            sidecar = f.split(".nii")[0] + ".json"
            if os.path.exists(sidecar) and classify_component(_load_json(sidecar)) == "phase":
                continue
            t1_candidates.append(f)

        t1_candidates = sorted(t1_candidates)
        if not t1_candidates:
            if raw_anat_file:
                raise ValueError(
                    "Explicit structural input was rejected as a phase image: "
                    f"{raw_anat_file}"
                )
            raise FileNotFoundError(
                f"No magnitude structural NIfTI found in {raw_anat_dir}"
            )
        if len(t1_candidates) > 1:
            choices = "\n  ".join(t1_candidates)
            raise RuntimeError(
                "Multiple structural candidates remain; pass --anat-file to pin one:\n  "
                + choices
            )
        src_t1 = t1_candidates[0]

    selected_dwi = {}
    directions = ("AP", "PA", "LR", "RL")
    for direction in directions:
        mag_prefix = select_magnitude(raw_diff_dir, direction)
        required_sources = {
            extension: mag_prefix + extension
            for extension in (".nii.gz", ".json", ".bval", ".bvec")
        }
        missing_sources = [
            path for path in required_sources.values() if not os.path.isfile(path)
        ]
        if missing_sources:
            raise FileNotFoundError(
                f"{direction}: selected magnitude series is incomplete:\n  "
                + "\n  ".join(missing_sources)
            )
        selected_dwi[direction] = required_sources

    if dry_run:
        if src_t1:
            ext = ".nii.gz" if src_t1.endswith(".nii.gz") else ".nii"
            dst_t1 = os.path.join(output_parent_anat, f"{subject_id}_T1w{ext}")
            print(
                f"[ANAT] [DRY-RUN] would link {os.path.basename(src_t1)} -> "
                f"{os.path.basename(dst_t1)}"
            )
        for direction, sources in selected_dwi.items():
            prefix = sources[".json"][:-len(".json")]
            print(
                f"[DWI]  [DRY-RUN] would link {os.path.basename(prefix)}.* -> "
                f"dwi_{direction}.*"
            )
        return

    os.makedirs(output_dwi_dir, exist_ok=True)
    os.makedirs(output_parent_anat, exist_ok=True)

    if src_t1:
        ext = ".nii.gz" if src_t1.endswith(".nii.gz") else ".nii"
        dst_t1 = os.path.join(output_parent_anat, f"{subject_id}_T1w{ext}")
        if os.path.exists(dst_t1) or os.path.islink(dst_t1):
            os.remove(dst_t1)
        os.symlink(src_t1, dst_t1)
        print(f"[ANAT] Created link -> {os.path.basename(dst_t1)}")

    for direction, sources in selected_dwi.items():
        for ext, src_file in sources.items():
            dst_file = os.path.join(output_dwi_dir, f"dwi_{direction}{ext}")
            if os.path.exists(dst_file) or os.path.islink(dst_file):
                os.remove(dst_file)
            os.symlink(src_file, dst_file)
        print(f"[DWI]  Linked {direction} magnitude -> dwi_{direction}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Robust Cluster Symlink BIDS Organizer")
    parser.add_argument("-d", "--raw_diff", help="Path to Erica's raw DIFF folder", required=True)
    parser.add_argument("-a", "--raw_anat", help="Path to Erica's raw T1 folder", default=None)
    parser.add_argument(
        "--anat-file",
        help="Exact native T1 NIfTI to link; use this to avoid directory-order guessing.",
        default=None,
    )
    parser.add_argument("-s", "--sub_id", help="BIDS Subject ID to generate (e.g., 7T_s008)", required=True)
    parser.add_argument("-o", "--out_root", help="Your personal DTI workspace folder root", default="/path/to/cluster_home/DTI")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the magnitude/phase decision for every direction "
                             "without creating any directories or symlinks.")
    args = parser.parse_args()

    organize_via_symlinks(
        args.raw_diff,
        args.raw_anat,
        args.sub_id,
        args.out_root,
        dry_run=args.dry_run,
        raw_anat_file=args.anat_file,
    )
