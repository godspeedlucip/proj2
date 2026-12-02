# Image-domain MARVEL: changes and verified results (2026-12-01)

## Scope and constraints

The latest RSTAR-STAM-PIDA network and its existing calibration were used as a
frozen parent. All implementation changes are in this MARVEL repository;
parent network code, weights and calibration were read only. Actual selected
MARVEL training and inference accept only observed sparse phase CBCT volumes,
static prior, frozen parent output, observed phase order, spacing and spatial
coordinates. GT and the original fixed valid mask enter losses/metrics only.
Neither projections, original time-window PAR, nor true source-phase PAR
enter the selected model. Earlier projection/PAR studies remain historical
diagnostics and are **not** the formal implementation or selected weights.

The parent checkpoint SHA-256 is
`d4170da22c99f6168d1b86bf52adfee8bf989323c2c52b153a1c3b169c9f3100`,
calibration `8ebcb2f0ca001ed631a6348c7f009c0dcdeda631a6ba7ce095f97fb72497634d`.
Both remained unchanged. The original scan split was retained: 44 train,
6 validation, 13 test. The test set was not used for model/scale selection.

## What changed

1. Strict image-only crop/cache contracts (`observed_data.py`,
   `pack_observed_banks.py`, `cache_observed_parent.py`), with provenance checks,
   1,056 train crops and all 24 fixed validation crops. The full-image parent
   replay uses the exact latest parent and its calibration. No diagnostic
   arrays are read by the production network.
2. New image-domain motion refiner (`observed_refiner.py`, `phase_refiner.py`).
   A target-to-source displacement is predicted from observed image features,
   bounded in physical millimetres, with self-phase identity. Multi-phase
   parent/sparse images are warped, and an image-domain static-prior proxy is
   formed; a shared and per-target residual U-Net corrects the frozen parent.
   This is a MARVEL-inspired adaptation, not a strict PAR-based reproduction.
3. Fixed supervision (`phase_refiner_loss` and `observed_loss`). The ROI is
   not intersected with motion support; out-of-bounds corrections fall back
   safely. Physical boundary, amplitude, spatial, phase and Jacobian
   regularizers and training-only GT image alignment are tracked. Thus the
   network cannot reduce the loss by moving a difficult region out of the ROI.
   The historical legacy training route is not the selected pipeline.
4. Crop/inference consistency: 16×64×64 supervised core, 8×16×16 halo; same
   physical context at training and inference. Additional uniform shifted
   tiling reduces tile-context sensitivity. Exact coverage is checked.
5. Image-domain multiscale correction (`observed_coarse.py`): full-field
   pooled observations and shared/phase residual heads complement local
   motion/refinement. The selected model also tested ordered temporal context,
   motion-label diagnostics, scan/crop weighting, EMA, and validation-only
   residual-strength/ensemble selection. All official checkpoint comparisons
   use fixed validation cases/all phases, not random one-scan validation.
6. Complete paired image-volume evaluation (`evaluate_observed_refiner.py`,
   `merge_phase_eval_v2.py`): same fixed metric support, physical intensity
   scaling, scan-equal mean, exact checkpoint lock and all scan/phase checks.
7. Experimental follow-up (`observed_stacked.py`,
   `pack_observed_stacked_base.py`, `train_observed_stacked.py`,
   `evaluate_observed_stacked.py`): a small identity-initialized additive image
   residual layer atop the immutable first selected base. Its full training/
   validation cache (44/6 scans, 1,080 crops) passed audit and an actual AMP
   training step. This branch is experimental, NOT the verified result below.
   Any future evaluation of the same 13 scans is a repeat; a new independent
   cohort would be needed for a fresh held-out claim.

## Locked selected model

- Fine ensemble: mean architecture epoch 85 (weight .25), high-phase epoch 95
  (.625), ordered-sequence epoch 25 (.125), fine residual strength .75.
- Dense coarse architecture epoch 40, coarse residual strength .50.
- Uniform original+shifted tilings, target batch 4, no XY flip inference.
- Selected entirely on the complete validation set. See
  `README-OBSERVED-MARVEL.md` and the local run
  `runs/20261201_observed_no_par/FINAL_TEST_SELECTION.json` for exact SHA-256
  lock. Checkpoints and run outputs are intentionally not committed.

## Actual paired evaluation

| Split / metric | Frozen parent | Parent + image-only MARVEL | Change |
|---|---:|---:|---:|
| Validation PSNR (6 scans / 61 phases) | 32.655751 | 33.581098 | +0.925348 dB |
| First independent test PSNR (13 scans / 131 phases) | 32.428593 | 33.252240 | +0.823647 dB |
| Test SSIM | 0.946550 | 0.954556 | +0.008005 |
| Test MSE | 1.492431e-6 | 1.238834e-6 | -16.99% |
| Test RMSE | 0.001208845 | 0.001100618 | -8.95% |

All six validation and all thirteen test scans improved in PSNR; the test
per-scan gains were 0.653–1.255 dB. Full validation gains were larger than
previous unshifted fine+coarse validation (+0.777416 dB). This is a genuine
improvement, but the requested +1 dB test target (absolute 33.428593 dB) was
**not met**: gap 0.176353 dB. No test-case results were used to adjust the locked
first model. 104 regression tests passed before the first independent test;
the current source tree, including the experimental residual stack, passed
107 regression tests before publication (16 existing dependency warnings).

Local artifact locations (not published):
`runs/20261201_observed_no_par/full_val_pure_image_shift_densecoarse/summary.json`,
`runs/20261201_observed_no_par/full_test_pure_image_locked/summary.json`,
`runs/20261201_observed_no_par/PROGRESS.md`.

## Follow-up experiments (2026-12-02)

The experimental residual stack finished all 45 epochs. The best fixed-patch
checkpoint (epoch 10, strength .75) improved the local frozen baseline only
0.026069 dB. Its actual complete 6-scan/61-phase validation was +0.914371 dB
relative to the parent, **0.010976 dB worse** than the selected base. It was
excluded; no second test was performed. A train-only strongly regularized
ridge residual probe likewise selected zero additional correction. The
validation-label spatial scaling oracle had a ceiling of only +0.05206 dB
for the predeclared bins; its oracle coefficients are not deployable.

New experimental methods remain separate from the verified first-test model:

- `observed_aniso.py`: anisotropic (4,2,2) pooled image-domain context keeps
  higher in-plane resolution than the existing isotropic coarse factor 4,
  processes full XY planes with a Z core of 8 pooled voxels and halo of 4,
  and uses compact train/val-only banks. An expanded subset pilot reached
  +0.48655 dB standalone fixed-patch PSNR, but only +0.02971 dB complementary
  gain over the existing local frozen base. The subset pilot is not eligible
  for final evaluation; full-data training is required.
- `observed_guidance.py`: trains the fine-scale image motion refiner with
  its final composed image, accounting for the frozen coarse residual in
  the shared residual target, instead of training both stages independently.
  This is an optional joint objective; historical protocols remain unchanged
  when guidance is disabled. Actual training-patch AMP gradients and fixed
  ROI passed. Formal 44-scan training is in progress.

All 112 repository tests passed after these additions (16 dependency
warnings). The first independent test result and its exact lock are unchanged.

### Full-data coarse/fine follow-up and sampling expansion

The full 44-train/6-val anisotropic branch finished 45 epochs, after an audit
of all 509 source phase volumes. Epoch 20 improved fixed-patch PSNR by
0.563506 dB as a standalone correction and +0.065987 dB over the existing
local base with the old coarse component replaced. The full-data fine model
trained with frozen coarse guidance reached +0.882814 dB on fixed validation
as a single fine model plus coarse. Joint fixed-validation covariance of
the two new checkpoints and prior fine candidates selected weights
`0.25*sequence-e25 + 0.50*guided-e25 + 0.125*old-coarse-e40 +
0.50*aniso-e20` as additive residual coefficients, giving +1.054771 dB on
the fixed validation patches versus +0.889054 dB for the exact incumbent.
This is **screening evidence only**, not a complete validation or test result.
The full-volume six-scan validation is being evaluated with these locked
weights and the same shifted fine tiling.

The optional mixed guidance and expanded crop sampler are experimental:
`observed_sampling.py` selects 20 genuinely new train-only crop origins per
scan, plus the original four fixed crops, with a balanced hard-error/uniform
distribution. Error labels only guide training sampling, never inputs.
Image fields are stored compactly and original validation banks remain
identical. The mixed guidance uses frozen isotropic and anisotropic image
corrections in the final reconstruction objective; its actual AMP backward
test was finite with full fixed ROI coverage. The new evaluator explicitly
labels any future repeat of the first test and requires complete validation
improvement before allowing it. Current regression: 114 passed, 16 dependency
warnings. The first independent test remains the only actual test result.

### Complete joint validation and discovered half-cache defect

The early joint candidate's actual full validation was +0.911465 dB, below
the first base (+0.925348 dB). The mature candidate's actual full validation
was +0.963716 dB (33.619466 dB), improving the first base by only +0.038368 dB.
Exact unscaled full-volume residual moments verify that the measured PSNR
agrees with the corresponding SSE algebra. A finer validation-only strength
grid recommended `.5625 fine / .4375 isotropic / .375 anisotropic`, with
mathematically derived +1.030919 dB (not a rerun/test measurement). This was
insufficient to justify repeating the historical test.

The expanded-cache audit uncovered a real defect in local HDF5's implicit
float32-to-float16 conversion: near exponent boundaries, e.g. `0.999924`
was stored as `0.5`, rather than rounded to `1.0`. In one actual sparse
training crop, 960 of 3,244,032 values differed by more than one half-precision
ULP; the previous anisotropic cache also contained affected sparse and
residual values. The original fine parent bank was checked on all 24 crops
of a representative training scan (77,856,768 values) and matched explicit
NumPy half conversion exactly. The defective expanded bank was never used
for formal training; the previously trained anisotropic model is retained
only as historical evidence. The first independent test result remains valid.

`observed_encoding.py` now explicitly converts to NumPy float16 **before**
HDF5 writes, rejects nonfinite/overflow values, and records a distinct checked
encoding in new caches. New expanded and anisotropic training refuse legacy
implicit-half banks; mixed guidance requires corrected anisotropic banks.
The integrated packer uses one exact observed image load per scan for both
corrected banks; older artifacts remain untouched. An actual corrected
training scan passed bit-exact comparison against the raw source for all 24
crops and 11 anisotropic phase volumes. The complete repository regression
now passes 116 tests (16 dependency warnings). Corrected full-data packing
and subsequent training are in progress; no second test has been performed.

The corrected full bank audit subsequently passed: 44 training and six
validation scans, 1,056 train crops (880 new origins and 176 original fixed
origins), 509 anisotropic phase volumes, all finite; every original validation
bank remains an exact symlink. The original fine-parent data audit compared
**3,170,893,824 values across all 44 training banks with zero mismatches**
against the raw observed parent and explicit NumPy encoding. Corrected
anisotropic and expanded fine models are now training on all 44 scans.
Resident loads also reject nonfinite values. Diagnostic subset warm starts
may use checkpoints fitted only on the original training split; formal runs
still require all 44 scans. To reduce the gap between local screening and
whole-volume validation, a supplemental geometry-only validation bank adds
96 uniform valid locations to the original 24 fixed locations (120 total
across the same six scans, with exact original crops). Its complete audit
passed; it does not alter the held-out test or original training validation.

### Combined train bank and updated validation-only screening

The repaired expanded direct model completed 45 epochs on all 44 training
scans; its best fixed-patch checkpoint was epoch 25. A second fine model is
trained with frozen coarse and anisotropic image residual guidance, using the
corrected banks. Its epoch 5 checkpoint achieved +1.00446 dB on the original
24 fixed validation patches when combined with the guidance models. A
four-fine-model plus two-coarse-model ensemble achieved +0.97442 dB on the
wider 120-patch validation screen. This is a proxy, **not a new full-volume or
held-out test result**. The first independent test remains +0.82365 dB.

The new read-only `CombinedObservedBank` unions the original and corrected
expanded training banks: four original fixed crops, sixteen original
additional crops, and sixteen newly sampled crops per scan (1,584 across all
44 scans). It rejects split, shape, spacing, provenance, encoding, and
unexpected overlap mismatches. Shared fixed locations retain the original
labels; the two sources are interleaved, and resident arrays are reused
without copying. Only the training bank changes, and the original six-scan
validation bank is preserved. The actual metadata audit and two-source GPU
smoke passed; formal full-data training is in progress. Regression:
117 passed (16 dependency warnings). The new frequency-fusion diagnostic
is validation-only and is not part of the locked inference protocol.

### Broader validation search and reduced inference batching overhead

All results here use the same six validation scans; the held-out test has not
been re-evaluated. Frequency-specific fusion improved the wide proxy by only
0.00253 dB. Parameter averaging of compatible full-data checkpoints was
audited and evaluated but was weaker than output-residual fusion (best
+0.95162 dB versus +0.97442). Common/phase-varying residual strength
calibration improved the fitted proxy by 0.01212 dB but only 0.00165 dB in
leave-one-scan-out validation. Reflection averaging was also rejected;
the optimized reflection coefficients were zero.

A broader 12-component validation-only search (eight fine, two isotropic
coarse, two anisotropic models) identified a more useful complement:
three fine networks (original e85, sequence e25, fully corrected mixed e10)
plus the original coarse e40 and both original and corrected anisotropic
models. The continuous 3-fine solution scores +1.00719 dB on 120 patches;
a rounded fixed setting scores +1.00704 dB (not full-volume evidence).
The new anisotropic residual ensemble keeps the original frozen guide as
a nonzero primary component, requires matched training context, and locks
both checkpoint hashes and normalized fusion weights. The fine normalized
weights are 0.20/0.15/0.65 (strength 0.625), coarse strength 0.3125,
anisotropic weights 1/3 and 2/3 (total strength 0.46875).
The actual batch-size benchmark reduced four-fine-candidate runtime from
2.382 s to 1.347 s on three representative validation crops, with normalized
RMS output difference 3.32e-6. Whole-volume validation of the above fixed
protocol with target batch 11 and shifted contexts is in progress.

The 1,584-crop combined full-data run was pruned after its saved epoch 25
because no epoch after epoch 10 improved the original fixed validation.
The wide covariance screen found only +0.00312 dB in-sample from adding its
checkpoints, with worse leave-one-scan-out gain, so the previously locked
three-fine solution was retained. No test cases were used for this choice.
For the final requested historical comparison, a separate immutable
selection manifest allows one disclosed repeat when the actual complete
six-scan validation improves at least 0.10 dB over the first locked model
and has at least 1.0 dB gain over the same parent. This is an explicit
follow-up to the earlier more conservative 0.20 dB screening margin, which
remains the default without the final-repeat manifest. The manifest checks
the original selection hash, complete validation summary hash, and exact
inference lock; test partitions must agree on its hash. The result is
reported as a repeat on the same 13 historical scans, not as a second
independent held-out experiment. No test data enter training, calibration,
selection or manifest generation.

The complete fixed-protocol full-volume validation is now finished: all
six scans and 61 cardiac phases, physical fixed-ROI PSNR **32.65575 ->
33.71524 (+1.05948 dB)**, every scan positive, MSE 1.19961e-6 and
RMSE 0.00106075. Exact full-volume residual covariance confirms the
reported actual PSNR (within 1e-6 dB); changing strengths would add only
0.00869 dB mathematically, so no strength change or further selection was
made. The final repeat selection manifest SHA256 is
7206a4cf00265cd97cdbafcbdaf56b999a775de7e605635252ce48d4d0a1d416,
with actual full-validation summary hash
9ec1a57522da4eadf4a2826a02cd9a7ca3acf66dd790eec2887df53e78939209.
The exact frozen protocol is now being evaluated once on the same 13
historical test scans (131 phases), with all metrics and unchanged fixed
ROI. No new result is claimed until all test partitions complete.

### Final historical repeat outcome (2026-12-02)

The separately frozen follow-up completed all 13 historical test scans and
131 phases. All six partitions exited successfully, matched the exact
validation lock and repeat manifest, and were merged with unchanged case
identity, physical ROI/metric support and parent baseline. The result is
a repeat on the original test split, not a new independent experiment.

| Metric | Latest frozen parent | First independent MARVEL | Locked historical repeat |
|---|---:|---:|---:|
| PSNR (dB) | 32.428593 | 33.252240 | 33.371679 |
| Paired mean PSNR gain (dB) | 0 | 0.823647 | 0.943087 |
| SSIM | 0.946550 | 0.954556 | 0.955616 |
| MSE | 1.492431e-6 | 1.238834e-6 | 1.204313e-6 |
| RMSE | 0.001208845 | 0.001100618 | 0.001085374 |

Every one of the 13 scans improved; four improved by at least 1 dB. The
repeat improved the first independent result by 0.119439 dB, but **did not
meet the requested test PSNR target**: the absolute target was 33.428593
dB and the shortfall is 0.056913 dB. The complete fixed validation result
remains +1.059485 dB. Neither the case-level test results nor its aggregate
were used to select or calibrate the locked follow-up. The two evaluation
artifacts are retained separately and immutably.

### Follow-up training-only complement hypothesis

To investigate the remaining 0.057 dB test shortfall without test-driven
parameter selection, a new optional fine model is trained against the
remaining residual of the **complete fixed image mixture**, not just its
individual coarse and original anisotropic branches. Its frozen guidance
computes the observed fine-reference residuals (e85 and sequence e25,
additive strengths 0.125 and 0.09375), original coarse e40 (0.3125), and
the two anisotropic residuals (total 0.46875, weights 1/3 and 2/3) from
existing observed image banks. The trainable fine residual has strength
0.40625 and initializes from the selected mixed e10 checkpoint. All
guidance references are explicitly hashed, frozen, and checked as nonzero
ensemble components at inference; no ground truth is passed into the
reference models. The only labels are supervised loss targets on training
crops, with the fixed ROI unchanged.

The actual two-training-scan/all-six-validation GPU smoke passed three
gradient steps and produced finite loss and 100% fixed ROI coverage.
The complete regression passed 133 tests (16 dependency warnings).
Formal training now uses the combined existing 1,584 crops from all 44
scans and no new data cache. It does not access the historical tests.

The full-parameter complete-mixture training was not retained: the best
fixed epoch 5 gain was +0.93086 dB; the wide 120-patch complement screen
improved the incumbent by only 0.00035 dB in-sample and worsened
leave-one-scan-out validation. The earlier frozen model stays unchanged.
Two conservative follow-up variants preserve pre-existing corrections:
(1) phase-head-only fine tuning, and (2) a zero-initialized sequence
attention residual extension with every original mean-model parameter
frozen. Both real GPU short tests passed. For the first, all 92
non-phase tensors remained bitwise identical and all 74 phase-head tensors
changed; for the second, all 166 original tensors remained bitwise
identical and the new residual head was active. Both formal runs use all
44 training scans and 528 pre-existing crops, fixed validation, no new
image artifacts, and no test data. Total regression: 135 passed.

Additional validation-only diagnostics showed increasing the observed
halo from (8,16,16) to (16,32,32) improved the raw wide proxy from
+1.00704 to +1.02041 dB; joint context fitting +1.02135, leave-one-out
improvement only 0.00622 dB. This is insufficient by itself to justify a
new test, and changes no deployed inference geometry. Observed-only
classical registration (geometric rather than labelled fitting ROI)
improved the parent-aligned mean by 0.17268 dB standalone, but its
complement to the selected mixture had negative leave-one-out improvement
(-0.00452 dB); it is not deployed. The user has explicitly authorized a
third historical test on the same 13 scans only after further full
validation improvement, which will be labeled non-independent.
