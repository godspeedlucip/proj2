# Original acquisition-time PAR MARVEL adapter

> **Current user constraint (2026-12-01 18:39):** pure image-domain production only, no projections. This earlier original-window route is retained as historical diagnostics and is excluded from current training, validation selection and final inference. Use `README-OBSERVED-MARVEL.md` for the current path.

This is the user-authorized alternative to the observation-only image-domain
MARVEL variants. **Only the original 12 contiguous acquisition-time PAR bins
from the previous MARVEL data are allowed. True source/cardiac-phase PARs,
GT-derived source contribution reconstructions and diagnostic phase-PAR
weights are not allowed in training, validation or inference.**

The fixed preprocessing recreates the previous short-scan and full-FDK
contributions with the original scanner geometry, acquisition order and ECG
indices. The ECG histogram describes how many acquired views from each
observed gate are mixed in an existing time window; it does not change group
membership or reconstruct a source-phase PAR. The network does not receive
raw measured projections directly. Raw data are needed only to recreate the
same original time-window cache when not already available.

The adapter consumes frozen latest-parent-derived fine reconstructions,
observed phase CBCT, static prior, the original short/full time-bin
contributions and their gate mixtures. It predicts a bounded residual from
window image features and expected observed image mixtures; it never forces
one motion field to explain a mixed window. Original cached 16x64x64 cores
are used for the adapter both in training and full-volume inference. The
frozen fine base retains its matched halo context. GT labels only enter the
fixed-ROI supervised loss. All parent code/checkpoints are read-only.

Entry points:

- `scripts/pack_observed_time_windows.py`: verifies original contiguous group
  indices, cache provenance, phase count, geometry and short-sum parity; packs
  observed windows only, train44/val6, never test.
- `scripts/train_observed_time_windows.py`: train adapter over an immutable,
  full-training no-PAR fine ensemble. Original 4 crops per scan, all44 train
  and all6 fixed validation for formal training. Smoke runs cannot be used as
  final checkpoints.
- `scripts/preflight_observed_time_window.py`: validation-only whole-grid
  original time-window reconstruction parity against the previous crop cache.
- `scripts/evaluate_observed_time_windows.py`: complete validation, then full
  held-out test only with a matching frozen validation lock. Supports bounded
  validation-selected fine and adapter residual strengths, and exact fixed
  physical ROI/metric protocol. Test cannot change any selected checkpoint
  or inference setting.

The no-PAR variants are retained independently for the ablation and as
possible frozen base candidates. Their strict schema still rejects all PAR
arrays. No actual experiment may use true source-phase PAR.
