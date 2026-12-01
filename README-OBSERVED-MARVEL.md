# MARVEL: observed-image-only reconstruction refinement (no real PAR)

Latest user constraint (2026-12-01 18:39): **formal training, validation
selection and deployment are entirely image-domain. Neither raw projections
nor original time-window PAR nor true source-phase PAR are used.** Historical
PAR/projection experiments are preserved as diagnostics, but their data and
checkpoints are excluded from the current production candidate set.

## Actual input contract

- Original observed per-phase sparse FDK reconstructions.
- Original static prior.
- Frozen latest RSTAR–STAM–PIDA (including its selected existing calibration)
  predictions, computed from those two observed arrays only.
- Observed phase order, voxel spacing, and spatial coordinates.

GT and fixed valid masks are used only for supervised losses and metric scoring.
There are no projection arrays, true PAR, phase contributions, true view counts,
or diagnostic calibration coefficients in the production model or crop bank.
The parent checkpoint and calibration hashes are preserved and verified. Training
does not reuse any real-PAR-trained weights.

observed_data.py builds a strict observation-only bank. Formerly computed
independent frozen parent predictions and permitted image/label crops are reused
without reading other datasets from their diagnostic containers. Actual training
loads only the new bank. Full validation exports an independent parent-only
cache; held-out test computes that parent directly from observed images.

## Model and objective

ObservedMotionRefiner estimates bounded target-to-source pull fields from the
observed phase sequence. It aligns the parent and sparse reconstructions, and
uses a simple image-domain motion-adjusted static proxy (not physical PAR):
static + mean(warped_parent - identical_coordinate_parent). Unsupported source
samples fall back safely; supervision ROI remains fixed, independent of fields.
The reconstruction combines a phase-shared residual network and per-target
residual network, with identity initialization, multi-scale context, direct
difference filters, temporal contrast supervision, GT-image alignment loss,
and physical motion constraints. Training-only GT alignment chooses the
warmup field checkpoint, then final reconstruction PSNR chooses the joint
model. No true PAR supervision or reference-PAR pseudo-labelled field is used.

The `dense_temporal` architecture additionally preserves the full observed
ordered-state parent and sparse image sequences (11 normalized ordered bins,
without assuming a cyclic endpoint), including the aligned source image
stacks. Compatible mean models can be extended with zero-initialized input
weights. A separately trained wider direct image branch has no motion fields.
The full-field coarse branch uses only pooled versions of the same observed
images and fixed label loss; its residual may be combined with fine models
using coefficients selected on validation alone. All branches use the same
44/6 scan split and fixed original metric ROI.

## Reproduction

The active run is runs/20261201_observed_no_par. Training banks are produced by
scripts/pack_observed_banks.py. A parent-only full validation cache is exported
by scripts/cache_observed_parent.py. Formal training uses
scripts/train_observed_refiner.py; complete paired evaluation uses
scripts/evaluate_observed_refiner.py. Test requires the completed six-case
validation lock. Parallel result partitions can be combined by
scripts/merge_phase_eval_v2.py. Only the original 44 train and 6 validation
scans are involved in training/model selection; the full 13/131 test is
reserved for the locked model.

Target: >=1 dB mean paired held-out test PSNR increase over the latest parent,
32.42859266873868 dB (target >=33.42859266873868 dB).

## Locked image-domain inference configuration (2026-12-01)

The complete validation selection is `runs/20261201_observed_no_par/FINAL_TEST_SELECTION.json`.
It identifies three full-training fine-scale checkpoints and a dense coarse
checkpoint (all no-PAR), with exact SHA-256 values. The fixed coefficients are:

| Correction | Checkpoint under the active run | Weight |
|---|---|---:|
| Fine mean | `formal_all44/epoch_0085.pt` | 0.25 |
| Fine high-phase | `formal_highphase_all44/epoch_0095.pt` | 0.625 |
| Fine ordered sequence | `formal_sequence_all44/epoch_0025.pt` | 0.125 |
| Fine blended residual strength | | 0.75 |
| Dense coarse residual strength | `formal_dense_coarse_all44/epoch_0040.pt` | 0.50 |

For fine inference, the core is 16×64×64, halo 8×16×16, original stride
and an additional shifted tiling are uniformly blended; target batch is 4.
This actual full validation over 6 scans / 61 phases increased scan-equal mean
PSNR from 32.65575070139302 to 33.58109829226789 dB (+0.9253475908748688 dB).
The exact full-volume residual-moment selection chooses the same two strengths.
The lock was written before any held-out parent cache was generated. The
formal held-out run uses precisely these checkpoint hashes and inference flags,
not weights or settings selected on the test set.
