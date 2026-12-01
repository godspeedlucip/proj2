# Phase-labeled MARVEL v2 Verification and Improvement Plan

**Goal:** Increase scan-equal full historical test PSNR by at least 1.0 dB over the latest frozen RSTAR+STAM+PIDA global residual model (32.4285926687 dB), preserving data and all non-MARVEL projects.

**Architecture:** First isolate the motion compensation mechanism with phase-labeled full-scan contributions and offline approximate reference fields on fixed validation crops. Then develop a deployable learned motion/prior/reconstruction refinement using only observed data at inference. Freeze the entire selected latest parent including global calibration; compare paired predictions using the original full-volume evaluation protocol.

**Global constraints:** Only modify advance/rstar-marvel or its own artifact directory. All other repositories, data, checkpoints and processes remain read-only. No test use for fitting or model selection. Record parent/checkpoint/code provenance, exact train (44)/validation (6)/test (13) split, same scanner geometry, 10/11 phases, common static valid mask, physical PSNR peak .05 and scan-equal aggregation. Do not claim +1 until actual full test evaluation proves it.

- [x] Verify selected parent checkpoint, global calibration hashes and existing full scan metrics.
- [x] RED/GREEN: exact phase partition and fixed-weight additivity with variable phase counts, zero field identity, differentiable out-of-bounds penalty and fixed mask fallback. Use tests/test_phase_v2.py.
- [x] GPU smoke: real T10/T11 projections, source-phase contributions for same physical validation crop with halo, comparison to cached static FDK. Offline reference registration on GT, no GT in deployable inference. Report fixed ROI prior delta, support, residual error, field statistics.
- [x] Extend diagnostics over fixed validation crops and compare short/full phase groupings; use source-phase model only if promising. If poor, distinguish registration quality from image-domain contribution limitations and test motion-conditioned reconstruction residual.
- [ ] Train controlled candidates on 44 train scans with fixed validation and compatible parent predictions. Preserve phase labels, halo and original physical mask. Inspect motion field magnitude and fallback; select model exclusively from training/validation.
- [ ] Validate full 6 scans using unchanged parent output protocol; iterate if not above parent by at least 1 dB. Lock checkpoint and inference settings before historical test evaluation.
- [ ] Run full 13 scans/131 phases paired metric audit. Verify artifacts, aggregate results, and original model untouched. Report honest target status.

**Tech stack:** existing project Python, PyTorch, TIGRE, existing calibrated parent. Reuse original read-only HDF5 data, bounded cache. GPU commands require local GPU access and selected physical device.

**Review focus:** variable phase count and label integrity; projection weights cannot be renormalized independently; field units/direction; fixed ROI vs support; parent global calibration identity/provenance; separation of GT-based diagnostic and deployable models.
