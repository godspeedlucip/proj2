# RSTAR–MARVEL

This project uses a frozen Stage II RSTAR4D + STAM + PIDA checkpoint to reconstruct ten cardiac phases. It prepares twelve acquisition-time PAR volumes for each target, estimates motion on that short scan, and compensates the same views' full-scan FDK contributions before intensity calibration.

## Dependencies

Use the RSTAR-pida checkout on [`restar-pida`](https://github.com/godspeedlucip/proj2/tree/restar-pida) at commit `2944ade37d10c3d988125dbcba094bb56466df99`. Install this project and the parent checkout in one environment.

```powershell
python -m pip install -e ../RSTAR-pida -e ".[test]"
python -m pytest -q
```

Projection preparation and the known-field experiment use the CUDA build of CERN TIGRE used by RSTAR-pida. The independent Stage II MP-Net is included in this project and uses the same environment.

## Prepare and reconstruct

```powershell
python -m rstar_marvel prepare case.json runs/case-cache --audit
python -m rstar_marvel infer run.json runs/static --cache runs/case-cache --static --device cuda
python -m rstar_marvel infer run.json runs/dynamic --cache runs/case-cache --checkpoint runs/train/best.pt --device cuda
```

The case JSON identifies `case_id`, `animal_id`, `origin` (`measured` or `simulated`), `projection_source`, `intensity_domain`, and the relative `projections` path to a floating `[N,V,U]` NumPy array. `views` records acquisition-ordered `ids`, `angles_rad`, and either `seconds` or the documented `frames_per_second`. Add `labels` for view phase labels or `gates` keyed by target phase, where each event contains `seconds` and optionally `heartbeat`. Target phase IDs are 1–10. Gate time and projection time use the same clock.

The `geometry` object provides `detector_shape_vu`, `detector_spacing_vu_mm`, `dso_mm`, `dsd_mm`, and a `grid` containing `shape` and a 4×4 voxel-center `affine` in physical ZYX millimeters. It accepts `padding_vu`, `fov_radius_yx_mm`, `full_quadrature`, and an optional short-scan override with `angle_span_rad` and `protocol`. The supplied TIGRE adapter supports centered circular cone geometry. The optional `calibration` contains polynomial `coefficients` in descending power order and a `preserve_zero` flag. Set `calibrated_intensity_domain` if calibration changes the domain. If available, use the original calibrated `sparse_fdk` as a relative path to a `[10,Z,Y,X]` array. The documented view-label path can instead generate that array from the same geometry.

The cache records view IDs, window times and spans, coverage, affine, intensity domain and the two weight sources. With `--audit` it includes direct-FDK additivity errors and their maps. A completed cache requires all ten windows. Static and dynamic inference read the same cache without reference CT. Spatial tiling preserves the full phase sequence and reuses the parent alignment and Gaussian overlap. Pass `--diagnostics` with full G1 dynamic inference to export the four PIDA reference routes.

## Motion model and training

[Engineering configuration](configs/engineering.json) shows the run layout. The `ablation` keys `use_stam` and `use_pida` select G1 (true/true), G2 (true/false) or G3 (false/true). All three use the same complete checkpoint. Use a separate output directory per group. The dataset JSON contains `train`, `validation` and `test` lists, each row with a `cache` path. Training and validation rows also have `target` and Boolean `roi` files in `[10,Z,Y,X]` order. Dataset paths resolve relative to the run configuration. Only MP-Net parameters enter the optimizer. Resumption checks the parent hash, split, schedule, motion protocol and ablation.

The author adapter uses `motion.kind = "author_adapter"`, a `factory` in `module:callable` form, a source and revision, and the explicit `field_kind`. The factory receives `options` and returns a PyTorch module. The module takes `[1,2,12,Z,Y,X]` and emits `[1,12,3,Z,Y,X]`. Specify `svf_xyz_voxels` with `integration_steps`, `pull_xyz_voxels`, or `pull_zyx_mm`. Verify the official adapter against an original sample export with `short_fdk`, `spar`, `source_affine_zyx`, `packed_input`, `fields_zyx_mm`, and `field_affine_zyx` in an NPZ at `motion.fixture`. Channel scaling and optional model-grid cropping/resampling are explicit in `motion.input`.

```powershell
python -m rstar_marvel verify-author run.json --device cuda
python -m rstar_marvel train run.json runs/train --device cuda
python -m rstar_marvel train run.json runs/train --resume runs/train/last.pt --device cuda
```

For engineering runs, set `motion.kind` to `"independent"` and pass `--engineering-fixture` to training. The bundled model accepts Stage II weights from the local MARVEL reproduction with matching `motion.options`. Set `motion.weights` to initialize from such a checkpoint. For original-author weights and numerical parity, use the author adapter and the official inference bundle and sample. [Author release](https://github.com/ZihengD/MARVEL_CardiacCT)

## Experiments

```powershell
python -m experiments.known_motion --parent parent.pt --output runs/known-field --save-caches
python -m experiments.inventory legacy-series-folder --duration-seconds 10 --output runs/inventory.json
python -m experiments.compare measurements.json configs/comparison.json runs/comparison
```

The known-field experiment compares static, 12-window and per-view compensation in stationary, slow and fast cases. It saves fixed-coordinate edge profiles, support, separate prior and reconstruction metrics, GPU memory, and the parent checkpoint SHA-256. The comparison manifest has `rows` declaring `animal_id`, `scan_id`, `phase`, `group`, `stage`, `condition` and a grid. Each included row gives path fields `prediction`, `target`, `roi`, `wall_points_mm` and `normals`. An excluded row gives an `exclusion` reason. In `comparisons`, `where` selects a stage, group or motion class, and `conditions` gives an ordered pair such as `["static", "marvel"]` or `["C","B"]`. Use `compare_group_gains: true` to pair the two named groups' static-to-dynamic gains by animal. The report includes measurable-profile counts, paired animal effects and a seeded bootstrap interval when at least two animals contribute.
