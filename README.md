# Cardiac cone-beam CT PICCS reproduction

A local, resumable implementation of the PICCS algorithm from Chen et al.,
*Time-Resolved Interventional Cardiac C-Arm Cone-Beam CT: An Application of
the PICCS Algorithm*, IEEE TMI 31(4), 907–923 (2012). It compares a shared FDK
prior, sparse phase FDK, TV and PICCS on Round 5 simulated data (10 states)
and on a real acquisition (11 **assumed** phase groups). The real data have
no independent phase ground truth.

## Environment and inputs

Python 3.9, NumPy, SciPy, tifffile, nibabel, Pillow and Matplotlib; install a
CUDA build of TIGRE 3 and PyTorch CUDA separately. Ax is Siddon and Atb is
matched for SART; FDK uses its own backprojection. Arrays are ZYX for volumes
and view/V/U for measurements. Constants in the original reconstruction
scripts and numeric settings in `configs/paper_local.json` serve different
purposes; the latter must not be tuned using these validation cases.

`--data-root` points to the tree containing `data/` and
`uniform_20_cycles/`. Source measurements are read-only. Round 5 projection
files, the original TIFF baselines, and the phase source CTs are not included
in this repository. `runs/` is local-only and ignored by Git.

## Verification and full experiment

```powershell
$py = 'D:/python/miniconda/env/env/common/python.exe'
$dataRoot = 'D:/desktop/课题2'
& $py -m unittest discover -s tests -v
& $py -m piccs workflow --data-root $dataRoot --out runs
```

The workflow checks both original-grid FDK baselines and a separate moving
sphere before formal runs. It benchmarks a full-grid single outer
iteration, checks fitting support, regenerates the simulation references,
runs the four-way comparisons and the alpha sweep, and writes
`runs/summary.md`. Run the **same** command to resume an interruption; do not
run two workflows against the same output directory. Completed products are
reused by fitting data, geometry, environment, algorithm and configuration
signature. Incomplete phases have no completion receipt. Iterative phases
checkpoint every five outer iterations. A new version/configuration requires
a separate workflow output root. The CUDA computation is serial and may
require multiple days at the 50-outer-iteration cap.

### Individual commands

```powershell
& $py -m piccs inspect --case sim-round5 --data-root $dataRoot --out runs/sim_round5
& $py -m piccs inspect --case real --data-root $dataRoot --out runs/real_assumed
Copy-Item configs/roi_sim_round5.json runs/sim_round5/roi.json
Copy-Item configs/roi_real_assumed.json runs/real_assumed/roi.json
$sim = 'runs/sim_round5/case.json'
$real = 'runs/real_assumed/case.json'
$cfg = 'configs/paper_local.json'
& $py -m piccs baseline --case $sim --out runs/sim_round5
& $py -m piccs baseline --case $real --out runs/real_assumed
& $py -m piccs phantom --out runs/phantom
& $py -m piccs reconstruct --case $sim --protocol all --config $cfg --out runs/sim_round5/main
& $py -m piccs reconstruct --case $sim --protocol all --methods piccs --phases 1,2 --alphas 0.0:1.0:0.1 --config $cfg --out runs/sim_round5/alpha
& $py -m piccs evaluate --case $sim --run runs/sim_round5/main --alpha-run runs/sim_round5/alpha --verify-reference --out runs/sim_round5/eval
& $py -m piccs reconstruct --case $real --protocol all --config $cfg --out runs/real_assumed/main
& $py -m piccs reconstruct --case $real --protocol every5 --config $cfg --out runs/real_assumed/holdout
& $py -m piccs evaluate --case $real --run runs/real_assumed/main --holdout-run runs/real_assumed/holdout --out runs/real_assumed/eval
```

The `reconstruct` command defaults to all phases and the four methods.
Use `configs/smoke_cuda.json` and a separate output folder for exploratory
one-round jobs. `inspect --case real` also accepts a complete zero-based
`--mapping` CSV or `--ecg` JSON with `view_times_s`, `r_peaks_s`, and optional
`bins`. ECG views outside brackets are recorded and excluded.

### Independent checks

- `every5` holds each phase's 5th, 10th, 15th, etc. acquisition in that group.
  Its 483 fit views determine the intensity minimum and shared prior.
  The 117 held views are read only for scoring. All predictions come from
  the fitting support, not the exported heart window, and all methods share
  the same valid held-ray mask. Aggregate residuals pool squared sums.
- The evaluation stage alone loads single-state CTs and projects each at all
  600 angles for independent FDK references. The simulation FOV and locked
  physical ROI are shared across methods. rRMSE uses the full valid
  reference range; noise uses the uniform ROI's sample standard deviation.
- Summaries include measured baselines, noise and image errors where
  applicable, paired differences, cine, profiles and real projection residuals.
  Device memory sampling is device-wide, not process-exclusive.
