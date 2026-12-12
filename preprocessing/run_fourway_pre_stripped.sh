#!/usr/bin/env bash
#SBATCH --job-name=fourway_full
#SBATCH --output=/path/to/cluster_home/DTI/%x_%A_%a.out
#SBATCH --error=/path/to/cluster_home/DTI/%x_%A_%a.err
#SBATCH --array=0-3%2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=16:00:00

# Pinned four-date batch: user-approved native-mask QC, 2026-11-03.
# No changes to the established processing algorithms or old derivative trees.
set -euo pipefail

readonly BASE="${DTI_BASE:-/path/to/cluster_home/DTI}"
readonly RAW_ROOT="${DTI_RAW_ROOT:-/path/to/raw_data}"
readonly BUNDLE="${DTI_BATCH_BUNDLE:-$BASE/Scripts/full_pipeline_2026-11-03}"

fail() { echo "ERROR: $*" >&2; exit 1; }
[[ -n "${SLURM_JOB_ID:-}" ]] || fail "Submit with sbatch."
[[ "${SLURM_CPUS_PER_TASK:-4}" == 4 ]] || fail "This batch is configured for 4 CPUs per task."

case "${SLURM_ARRAY_TASK_ID:-}" in
  0) readonly SESSION=SESSION_S003 MASK_FOLDER=S003 SOURCE_SUBJECT=7T_s003 ;;
  1) readonly SESSION=SESSION_S026 MASK_FOLDER=S026 SOURCE_SUBJECT=7T_s026 ;;
  2) readonly SESSION=SESSION_S029 MASK_FOLDER=S029 SOURCE_SUBJECT=7T_s029 ;;
  3) readonly SESSION=SESSION_S030 MASK_FOLDER=S030 SOURCE_SUBJECT=7T_s030 ;;
  *) fail "Expected array index 0, 1, 2 or 3." ;;
esac

readonly QC_DIR="$BASE/${SESSION}_mask_native_qc_2026-11-02"
readonly QC_SUMMARY="$QC_DIR/stage1_summary.txt"
readonly PROVIDED_MASK="$QC_DIR/mask_t1_geometry_candidate.nii.gz"
readonly RUN_LABEL="${SESSION}_fourway_1m_5_250_2026-11-03"
readonly RUN_DIR="$BASE/$RUN_LABEL"
readonly LAUNCH_LOCK="${RUN_DIR}.launching"
readonly TOPUP_CONFIG="$BUNDLE/b02b0_1mm.cnf"

[[ -f "$QC_DIR/STAGE1_COMPLETE.txt" ]] || fail "Missing native QC completion: $QC_DIR"
[[ -f "$QC_SUMMARY" ]] || fail "Missing native QC summary."
grep -Fxq "session=$SESSION" "$QC_SUMMARY" || fail "QC session mismatch."
grep -Fxq "subject=$MASK_FOLDER" "$QC_SUMMARY" || fail "QC mask-folder mismatch."
[[ -f "$PROVIDED_MASK" ]] || fail "Missing approved candidate mask: $PROVIDED_MASK"

# Pin exactly the T1 reviewed in QC, not a different file found by directory order.
RAW_ANAT_FILE="$(sed -n 's/^t1=//p' "$QC_SUMMARY")"
[[ -n "$RAW_ANAT_FILE" && "$RAW_ANAT_FILE" != *$'\n'* && -f "$RAW_ANAT_FILE" ]] || fail "Missing or ambiguous QC source T1."
readonly RAW_ANAT_FILE
readonly RAW_ANAT_DIR="$(dirname "$RAW_ANAT_FILE")"

# The source tree contains both DIFF and diff. Reject duplicate matches.
[[ -d "$RAW_ROOT/$SESSION" ]] || fail "Missing acquisition directory."
DIFF_DIRS=()
while IFS= read -r DIFF_MATCH; do
  DIFF_DIRS+=("$DIFF_MATCH")
done < <(find "$RAW_ROOT/$SESSION" -mindepth 1 -maxdepth 1 -iname diff -print | sort)
[[ "${#DIFF_DIRS[@]}" -eq 1 ]] || fail "Expected exactly one DIFF/diff folder for $SESSION."
readonly RAW_DIFF_DIR="${DIFF_DIRS[0]}"
[[ -d "$RAW_DIFF_DIR" ]] || fail "Diffusion input is not a directory."

for REQUIRED_FILE in process_dwi_cluster_pre_stripped.py organize_fourway_inputs.py b02b0_1mm.cnf mask_approvals.json
do
  [[ -f "$BUNDLE/$REQUIRED_FILE" ]] || fail "Missing bundled file: $REQUIRED_FILE"
done
[[ ! -e "$RUN_DIR" && ! -L "$RUN_DIR" ]] || fail "Output already exists: $RUN_DIR"
mkdir "$LAUNCH_LOCK" 2>/dev/null || fail "Output already reserved: $LAUNCH_LOCK"
cleanup_lock() { rmdir "$LAUNCH_LOCK" 2>/dev/null || true; }
trap cleanup_lock EXIT

unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
source /path/to/cluster_home/anaconda3/etc/profile.d/conda.sh
conda activate dti_env
export FSLDIR=/usr/local/fsl-6.0.7.7
source "$FSLDIR/etc/fslconf/fsl.sh"
export PATH="$FSLDIR/bin:$PATH" FSLOUTPUTTYPE=NIFTI_GZ
export MRTRIX_NTHREADS=4 OMP_NUM_THREADS=4 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=4
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

command -v eddy_cuda10.2 >/dev/null 2>&1 || fail "eddy_cuda10.2 unavailable."
nvidia-smi -L || fail "No allocated GPU."
echo "SESSION=$SESSION MASK_FOLDER=$MASK_FOLDER OUTPUT=$RUN_DIR"

python "$BUNDLE/organize_fourway_inputs.py" \
  -d "$RAW_DIFF_DIR" -a "$RAW_ANAT_DIR" --anat-file "$RAW_ANAT_FILE" \
  -s "$RUN_LABEL" -o "$BASE" --dry-run
python "$BUNDLE/organize_fourway_inputs.py" \
  -d "$RAW_DIFF_DIR" -a "$RAW_ANAT_DIR" --anat-file "$RAW_ANAT_FILE" \
  -s "$RUN_LABEL" -o "$BASE"

case "$RAW_ANAT_FILE" in
  *.nii.gz) ANAT_LINK="$RUN_DIR/anat/${RUN_LABEL}_T1w.nii.gz" ;;
  *.nii) ANAT_LINK="$RUN_DIR/anat/${RUN_LABEL}_T1w.nii" ;;
  *) fail "Unsupported T1 suffix." ;;
esac
[[ -f "$ANAT_LINK" ]] || fail "Organized T1 link missing."
cp -p "$BUNDLE/mask_approvals.json" "$RUN_DIR/mask_approvals.json"
cp -p "$QC_SUMMARY" "$RUN_DIR/native_mask_qc_summary.txt"

COMMON_ARGUMENTS=(
  -i "$RUN_DIR/dwi" -a "$ANAT_LINK"
  --source-subject "$SOURCE_SUBJECT" --source-session "$SESSION"
  --threads 4 --streamlines 1000000 --min-length-mm 5 --max-length-mm 250
  --dwi-mode four-way --anatomy-mode pre-stripped-rigid
  --brain-mask "$PROVIDED_MASK"
  --dwi-bias-correction post-eddy-masked-n4
  --topup-config "$TOPUP_CONFIG"
  --eddy-command eddy_cuda10.2 --eddy-repol
)

python "$BUNDLE/process_dwi_cluster_pre_stripped.py" "${COMMON_ARGUMENTS[@]}" --preflight-only
python "$BUNDLE/process_dwi_cluster_pre_stripped.py" "${COMMON_ARGUMENTS[@]}"

echo "Full pipeline completed: $RUN_DIR"
echo "Next: inspect EDDY, registration, 5TT/GMWMI and tractography outputs."
