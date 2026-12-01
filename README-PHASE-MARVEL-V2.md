# RSTAR–MARVEL v2: actual cardiac phase grouping and frozen latest PIDA parent

**DIAGNOSTIC ONLY (user clarification 2026-12-01):** True source-phase PAR is unavailable in actual training/inference. This route is retained solely to investigate the mechanism. It is not the final model; use the separate no-PAR observed reconstruction pipeline.

## Objective and protocol

This experimental branch only changes MARVEL. The latest RSTAR+STAM+PIDA
global residual composition, its six correction models, and the original data
are read-only. The parent is the one documented in
../rsatr-pida-2/README-GLOBAL-PRIOR-RESIDUAL.md, rather than the older
Stage II PIDA checkpoint.

- Host checkpoint SHA256:
  d4170da22c99f6168d1b86bf52adfee8bf989323c2c52b153a1c3b169c9f3100.
- Six-model correction SHA256:
  8ebcb2f0ca001ed631a6348c7f009c0dcdeda631a6ba7ce095f97fb72497634d.
- Latest parent's observed historical full-test PSNR: 32.42859266873868 dB.
  Target: >=33.42859266873868 dB under the unchanged 13-scan, 131-phase
  historical full-volume evaluation protocol. Full validation reference:
  32.65575069432397 dB on 6 scans/61 phases.
- Training uses only the original 44 train scans. Validation selection uses
  the 6 val scans; historic test cases are not used for fitting.
- Exact parent identity, split, baseline and metric protocol are recorded in
  runs/20261201_phase_validation/provenance.json. This is a repeated known
  test set; final results should be described as retest, not a new blind test.

## Modification

1. Partition all acquired views by actual source phase label, including 10/11
   phase cases. Reuse the single full-scan FDK filtering and fixed global
   weighting. Recompute original raw FDK and test contribution additivity
   before any quantization.
2. Predict shared target-to-source millimeter pull maps from observable
   parent/sparse FDK/phase-contribution features. Same-phase field is exactly
   zero; displacement component magnitude is bounded. Warp the raw linear
   contributions, add only the warp-minus-identity delta, and calibrate once.
   The original static prior is used for any unsupported target location.
3. A local motion-conditioned residual network combines compensated prior,
   aligned phase features and unchanged calibrated parent's prediction. Its
   zero-initialized head reproduces the parent exactly. It can be ablated with
   --no-motion or --prior-only. This is a MARVEL adaptation, not a
   claim of paper-identical MP-Net reproduction.
4. Fixed central 16x64x64 supervision, 8x16x16 halo, fixed ROI in all
   supervised losses. Differentiable sampling overflow penalty and physical
   smoothness, magnitude and optional GT registration-consistency training
   losses. GT is never an inference input. Checkpoint selection uses fixed
   validation patches with all phases; full-volume selection is required prior
   to the historical 13-scan test. Inference blends residuals with the same
   halo/core geometry rather than silently enlarging motion tiles.

## Actual verification (2026-12-01, in progress)

- Reference registration diagnostic: pilot T11/T10 validation scans, same
  cached location with halo, two target phases each. Full-scan phase grouping
  improved prior PSNR by +0.387, +0.068, +2.124, +0.428 dB; center ROI
  support 100%. Exact raw phase sum error ~4e-7; reconstructed FDK parity
  ~2.1e-5 / 6.1e-6. Reference registration uses GT offline only.
- Complete fixed validation set: 6 scans, 24 spatial crops, 244 phase-crops.
  The reference-compensated prior gains +0.7942703 dB (scan equal), all 6
  scans improved, mean fixed core ROI support 99.9998601%. Per-scan gains:
  +0.42935, +1.08657, +1.04284, +0.63087, +1.10273, +0.47326 dB.
  Still an offline GT-derived diagnostic, not a learned result.
- Exact latest parent full validation replay: all 6 scans/61 phases,
  mean 32.65575069432524 dB vs archived 32.65575069432397 dB.
  Max exact raw PAR additive relative error on initial 16 completed caches
  3.89e-7.
- Real two-epoch smoke (1 train and 1 val T11 scan, 10 updates/epoch) finished.
  Fixed val prior +0.01970 dB, final +0.01567 dB; support 100%. Not a measure
  of the final model and not a completed +1 dB result.
- Original/new unit regression and targeted tests have passed; see run logs.
- The first 10-epoch expanded diagnostic was externally terminated (SIGTERM)
  before producing a checkpoint. It is not used for results or model selection.
  Sequential crop-bank preloading is tested to avoid repeated HDD seeks.
  The full cache jobs continue on nonoverlapping train index ranges.
- Training cache stores parent and PAR scaled by .02, with PAR float16 to
  limit disk usage; exact unquantized raw sum verified first. On four actual
  first-val halo crops, stored PAR sum relative error 0.00126–0.00384 due to
  half-precision cancellation. Reconstruction uses exact float32 raw FDK
  plus differences so zero motion remains exact. Validation/test parent
  predictions are stored at float32.

## Commands and paths

From the MARVEL directory, use the actual
/data2/liuyang/proj_2/rstar/venv/bin/python interpreter. Before GPU
commands check current device occupancy in GPU-authorized execution; set
CUDA_VISIBLE_DEVICES, never interrupt another task, set
PYTHONDONTWRITEBYTECODE=1. For latest-parent replay/evaluation use
PYTHONPATH=$PWD:/data1/liuyang/proj_2/advance/rsatr-pida-2/candidates/pida_native_residual_v7.
For independent MARVEL train and oracle diagnostic use
PYTHONPATH=$PWD:/data1/liuyang/proj_2/advance/rstar-pida.
Each long task has a PID and log inside the MARVEL run directory.

- scripts/phase_oracle_v2.py: reference-motion pilot compares dominant
  time-window label, phase short scan, and phase full scan.
- scripts/cache_latest_parent_v2.py: prepare only train/val cases, full
  calibrated parent, phase raw contributions. Destination
  /data2/liuyang/proj_2/rstar-marvel/v2_20261201/cache; --start-index
  and --stop-index can partition cases. Complete entries are skipped;
  only the same MARVEL run may be resumed.
- scripts/phase_oracle_cache_v2.py: all fixed validation patches and real
  phases, reference fields estimated from GT only for offline diagnostic.
- scripts/train_phase_refiner_v2.py: real short training with --smoke
  (not suitable for full test), regular full-data training otherwise. All 44
  train and all 6 val caches must exist for formal training, best selected
  by fixed complete validation-patch evaluation. AdamW, PolyLR power .9.
- scripts/evaluate_phase_refiner_v2.py: full-volume paired evaluation
  with fixed original valid mask. Test mode requires checkpoint-matched
  completed 6-scan validation lock and full SSIM/MSE/RMSE/PSNR evaluation.

Only the new MARVEL branch/cache is modified. The legacy MARVEL checkpoint,
paired HDF5 links, old test records and latest parent are preserved.
