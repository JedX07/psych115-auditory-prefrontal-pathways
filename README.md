# Auditory–prefrontal pathways (PSYCH115 final project)

Code for *Prefrontal Connectivity of the Planum Polare and Planum Temporale* (Jeddy Xu,
December 2026): 7T diffusion MRI preprocessing, tractography and statistical analysis in
five participants.

- `preprocessing/` — distortion, motion and bias correction, and fiber-orientation
  estimation (FSL TOPUP and EDDY, N4, MRtrix3).
- `tractography/` — seeding, probabilistic tracking (MRtrix3 iFOD2), endpoint assignment
  and quality control.
- `analysis/` — surface coverage, the primary contrast and its interval, five-parcel
  coverage, and the filtering comparisons (scilpy, DIPY).

Software: MRtrix3 3.0.8, FSL 6.0.7, FreeSurfer, scilpy 2.3.0, DIPY 1.12.1, Python 3 with
NumPy, SciPy and nibabel.

This code has been modified to protect participant privacy: scan dates and file paths are
replaced with placeholders. MRI data are not included, so the scripts will not run as they
are. One participant (S017) was preprocessed with an earlier version of the same pipeline.
Further scripts are available on request.
