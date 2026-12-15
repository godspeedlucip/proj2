# Round contrast data generation

This is a copy of the Round contrast simulation pipeline. On the standalone
`get_data` branch, these files are at the repository root.

- `generate_round1_contrast_recon.py`: phase projections, full prior, and sparse FDK reconstructions.
- `generate_round1_contrast_gt.py`: matched per-phase GT from full-angle projection and FDK of each phase CT.
- `generate_round1_contrast_gt_direct.py`: per-phase GT resampled directly from source CT on the same output grid.
- `generate_round1_contrast_mask.py`: annotated phase segmentation masks mapped to the GT/reconstruction grid.
- `generate_pig_first_phase_prior.py`: shared HU-to-attenuation conversion and reconstruction postprocessing.
- `series_calibration.py`: per-series calibration lookup and post-FDK polynomial application.
- `utils/` and `moni/`: copied implementations used by the scripts above.
- `settings/`: Round settings, cycle CSVs, and Round 1–6 heart calibration CSVs.

## Registered noncontrast heart reconstruction

See [the noncontrast guide](README_noncontrast.md) for the four separate
entry points and Python API. Extract the private settings package
`get_data_noncontrast_local.zip` at the repository root. Its files stay
in the ignored `settings/noncontrast_local/` directory. Run
`generate_round1_noncontrast_recon.py` with `--list` to check registration
and phase mapping, then replace `--list` with `--output-root <directory> --with-gt`
to produce the mixed Prior, sparse FDK and full-view GT volumes.

## Generate the 10-phase heart training set

Run the two commands below for each round. The first writes the full Prior and ten
gated FDK inputs. The second writes ten direct CT targets and their validity masks.
Use the same output root for both.

Clone the `get_data` branch as a folder named `get_data`. The public branch
contains source code and the older example settings. For the H pipeline,
use the separate local calibration package in a private run directory.
The existing local project already contains these files. For a new machine,
export the code without Git metadata into a fresh directory, then unpack
the authorized local archive there so its settings replace the examples.
Keep the calibration files out of public commits.

```powershell
# From a clone of the get_data branch, with the local package in the parent folder
git archive --format=zip --output=../get_data_source.zip HEAD
Expand-Archive -LiteralPath ../get_data_source.zip -DestinationPath ../run/get_data
Expand-Archive -LiteralPath ../get_data_H_local.zip -DestinationPath ../run/get_data -Force
Set-Location ../run/get_data
```

Keep the AHFP source folders in `../data/pig/AHFP-Round-1` through
`../data/pig/AHFP-Round-6` and the crop manifests and their sparse index files
under `../data/heart_external_metal_crop_20261211`. These source data are external.
The H projector below uses the project's Windows CUDA/TIGRE environment.

In PowerShell, activate the project's 4dgs environment and run from this folder.

```powershell
$out = '..\outputs\heart_h_pair'
foreach ($n in 1..6) {
    python .\generate_h_pair.py --round $n --output-root $out
    if ($LASTEXITCODE -ne 0) { throw "Prior and FDK failed in round $n" }
    python .\generate_h_gt_direct_no.py --round $n --output-root $out
    if ($LASTEXITCODE -ne 0) { throw "Direct GT failed in round $n" }
}
```

For a single example use round 4 and append
`--series Stent_4_7533/Heart_with_contrast_back` to both invocations.
Append `--list` to both for a configuration check. With TIFF output, all
63 cases need about 142 GB of disk space. Use a fresh output root for changed settings.

| Location under the output root | Data |
|---|---|
| `h_pair/roundN/<series>/prior_image.tif` | One full-view Prior from 600 views |
| `h_pair/roundN/<series>/phase_XX_reconstruction.tif` | Gated FDKs for phases 01–10 |
| `gt_direct_no_h/roundN/<series>/phase_XX_gt.tif` | Direct CT targets with the same phase-specific contrast support and case-specific beta |
| `gt_direct_no_h/roundN/<series>/phase_XX_gt_valid_mask.tif` | Validity masks for loss and metrics |

The full Prior and gated FDK share one set of contrast-modulated projections,
signed streak contributions and detector noise draws. Each phase uses only
its assigned views. The gated inputs use the full-view H gains without an
independent per-phase noise fit. The image grid is 256 × 288 × 288 in ZYX
order with 0.456449 mm isotropic spacing.

The direct GT applies the matching beta increment on the source grid before
trilinear resampling. Its within-phase temporal modulation has zero mean.
It has no post-reconstruction polynomial, simulated streaks or added grain.
The legacy direct CT command with `--no-calibration` alone omits the H increment.
Keep matching round and full series identifiers when pairing outputs.

## H-iso enhanced Prior with streaks and grain

`--prior-noise contrast` and `--prior-noise h` select the same H_ISO_1 baseline.
The previous native LV_WIDE_1 option is now `--prior-noise legacy-contrast`.
Without a noise flag, reconstruction remains clean. Bare `--prior-noise` still selects grain-only iso.

Run the following command in `get_data` with the project's 4dgs environment, TIGRE and OpenCV.
Omit `--series` to process the whole round. Use the full relative series key,
including subdirectories in round 5. Use `--list` to verify settings and phase
assignments before reconstruction.

```powershell
python generate_round1_contrast_recon.py `
  --round-root ../data/pig/AHFP-Round-1 `
  --settings-csv settings/heart_only/round1_heart_gt_settings.csv `
  --calibration-csv settings/heart_only/round1_heart_calibration.csv `
  --cycle-csv settings/heart_only/cycle.csv `
  --output-root ../outputs/heart_h `
  --series Control_1_7569/Heart_with_contrast_back `
  --prior-noise contrast --output-format tif
```

Results go to `<output-root>/contrast_h_prior/roundN/<relative-series>/`.
This profile reconstructs only the full-view Prior from phases 01–10 in all
six rounds (600 views, 256 × 288 × 288 voxels at 0.456449 mm, Ram-Lak).
It does not write sparse phases, GT or masks. The enhanced clean Prior may
differ in contrast from the source CT and existing GT. Allow about 340 MB per
series for TIFF, or 21.4 GB for all 63. Use a volume with sufficient free space.

| Output stem | Contents in mm⁻¹ |
|---|---|
| `prior_image_clean` | Time-varying anatomy after the calibrated enhancement change, before noise |
| `prior_noise_streak` | Signed H residual reconstructed from the change in projections |
| `prior_noise_grain` | Signed NC_PG_1 grain from the transmitted signal with both enhancement and streaks |
| `prior_image` | Clean + streak + grain, in float32 |

### Per-series calibration and replay

The `prior_h_*` fields in each `roundN_heart_calibration.csv` select the original-polynomial
baseline by round and complete series key. The four scalars apply once each.

| Field after `prior_h_` | Meaning |
|---|---|
| `beta` | Add beta times the masked positive material projection to the dynamic anatomical projections |
| `alpha` | Scale the signed, path-weighted E residual with this H multiplier and floor the resulting line integrals at zero |
| `f`, `g`, `g_source` | Use the calibrated transmission factor and image grain gain without refitting. The FDK response and seeds come from the existing NC_PG_1 fields |
| `lower_hu`, `upper_hu`, `q95`, `scale_e` | Segmentation and spatial transfer calibration already represented in the masks and projection weights |
| `c0`, `a0`, `alpha_original` | Unmatched-input reference measurements for audit only |
| `c`, `target_a`, `a`, `final_c`, `grain_sd` | Expected contrast before noise, target and measured streak RMS, final contrast and grain standard deviation |
| `status`, `matched`, `flags` | Calibration status and series review notes |
| `file`, `config`, `sha256`, `config_sha256`, `record_sha256` | Relative bundle and shared config, integrity digests and original record digest |

Keep `settings/heart_only/prior_h_v1/` and the shared measured bank
`prior_contrast_lv_v1.npz` together with the settings. The H bundles include
per-phase masks, motion, detector tracks, path weights and per-view/per-level checks.
There is no dependency on the experimental work folders. The calibrated values
are a set. Changing a scalar in isolation invalidates the stored fit.
The H path does not additionally apply the legacy LV_WIDE_1 simulation or the
grain-only iso gain. It checks the base projection energies, nine five-slice
measurements and grain amplitude before saving. Inspect `prior_noise_result` in
`reconstruction_config.json` and the round manifest for the measured values.

Cases with `matched=0` retain the best baseline contrast under the original
polynomial. The experimental extrapolation is excluded. Preserve all review
flags, including estimated segmentation and projection-only grain gain,
when selecting training cases.

The calibrated projector in `h_projector` includes the TIGRE-derived source,
its copyright notices, and the Windows x64 CUDA 11.8 build for this workstation (sm_89).
To rebuild on compatible hardware, use an x64 Visual Studio developer prompt
inside `h_projector` with the matching CUDA toolkit and run
`nvcc -O3 -std=c++14 -arch=sm_89 --shared rectangle.cu -o projector_h.dll`.
Recheck the fitted replay after compiler or GPU changes. The H cache tracks
the inputs, bundle, H code and projector. Use `--overwrite` to force regeneration.

## Contrast and grain simulation on the native grid

Use `--prior-noise legacy-contrast` for the calibrated LV_WIDE_1 projection residual
and NC_PG_1 detector noise. Run in `get_data` with TIGRE and OpenCV installed.

```powershell
python generate_round1_contrast_recon.py `
  --round-root ../data/pig/AHFP-Round-1 `
  --settings-csv settings/heart_only/round1_heart_gt_settings.csv `
  --calibration-csv settings/heart_only/round1_heart_calibration.csv `
  --cycle-csv settings/heart_only/cycle.csv `
  --output-root ../outputs/round_contrast_noise `
  --series Control_1_7569 --prior-noise legacy-contrast --output-format tif
```

Append `--list` to validate the selected settings and phase mapping. Remove
`--series` for a full round. For another round, change the source folder and
both round-specific CSV names. Use the full relative series path to select a
particular position. This profile writes full-view Priors into
`<output-root>/contrast_prior/roundN/<relative-series>/`. It uses all 11 phases
in round 1 and 10 phases in rounds 2–6. The native output spacing can differ
from the isotropic GT grid. Separate output stems support TIFF and NIfTI.

| Stem | Float32 values in inverse millimetres |
|---|---|
| `prior_image_clean` | Calibrated reconstruction of the time-varying CT before residuals and random noise |
| `prior_noise_streak` | Signed structure reconstructed from the change in log projections |
| `prior_noise_grain` | Signed detector noise reconstructed using the final transmitted signal |
| `prior_image` | Sum of the preceding three volumes in the listed order |

The CT is metal-cropped before projection. Phase-centered relative changes
preserve the subject's mean LV attenuation. The forward model also projects
a neutral LV and computes the historical absolute-target projection for
the legacy residual gates. It derives nine LV tracks and local ray directions
from the current geometry. No previous case reconstruction is required.
Directional and depth-dependent gains act on measured residuals before
Ram-Lak FDK. This is an empirical model of enhancement-associated streaks.
It does not simulate a metal implant or a calibrated polyenergetic spectrum.

### Calibration controls

Edit the selected row in `settings/heart_only/roundN_heart_calibration.csv`.
Each field below has the prefix `prior_contrast_`.

| Field | Role |
|---|---|
| `model`, `config` | LV_WIDE_1 and the shared JSON calibration, relative to the CSV |
| `mode` | `lv` uses at least two aligned IMxxxxx_mask.nii.gz files. `grain_only` explicitly bypasses both LV modulation and streaks. Round 6 Control_1_7569 back has no LV labels and uses this fallback. |
| `gain` | Multiplier on the entire structured projection change. 1 reproduces the study, 0 retains time modulation and random grain. |
| `time_scale` | Relative time fluctuation after centering within each phase, default 0.45 |
| `water_mu`, `lv_label`, `lv_edge_mm` | Neutral attenuation 0.020, label 2, mask transition 1.4 mm |
| `sigma_views` | Trend width along the measured residual sequence in frames |
| `sigma_balanced_px`, `sigma_coherent_px` | Detector-plane Gaussian scales of 0.85 and 2.65 pixels |
| `gate_sigma_px`, `gate_factor`, `gate_threshold`, `periphery`, `window_taper_px` | Enhancement support and soft boundaries |
| `legacy_gain`, `legacy_split_sigma_px` | Historical residual contribution and detector bandwidth |

`prior_contrast_lv_v1.json` holds shared angular, axial and legacy coefficients
and the detector ROI. `prior_contrast_lv_v1_views.csv` carries 600 time samples,
the eight LV shifts, the reference Q75 and transmission-fit flags.
`prior_contrast_lv_v1.npz` contains the measured reference distributions and two
residual banks. Keep all three files together. The JSON records the bank SHA-256.
The existing `prior_noise_*` fields still control native geometry, detector
statistics, seeds and FDK response. Legacy contrast mode recomputes the single
transmission factor from the structured projections and uses projection-only
gain, independent of `native_f` and `native_image_gain`. Without qualifying
enhanced rays the structure component is zero and the reason is recorded.

Check `reconstruction_config.json` and `manifest.json` for the active parameters,
measured data digests, effective transmission, LV mean drift and branch amplitudes.
Changing the selected settings, source or mask file metadata, or calibration
inputs invalidates reuse. Use `--overwrite` after editing implementation code.

## Optional NC_PG_1 noise for the full-view Prior

Run from `get_data` with TIGRE. Choose a new output directory per round and
mode. Without `--prior-noise`, the original clean Hann pipeline is unchanged.
All noise modes require the matching heart settings and calibration CSVs.

```powershell
python generate_round1_contrast_recon.py `
  --round-root ../data/pig/AHFP-Round-1 `
  --settings-csv settings/heart_only/round1_heart_gt_settings.csv `
  --calibration-csv settings/heart_only/round1_heart_calibration.csv `
  --cycle-csv settings/heart_only/cycle.csv `
  --output-root ../outputs/round1_noise `
  --series Stent_3_7550 --prior-noise iso --output-format tif
```

* `--prior-noise iso` (also `--prior-noise`) uses the current 0.456449 mm heart
  grid, phases 01–10 and nominal scan geometry. Only the Prior gets noise.
  Sparse phases keep the original clean Hann reconstruction. Their grid
  remains compatible with GT and mask generation.
* `--prior-noise native` replays the ten-case study. It uses the native source
  grid, bilinear XY doubling, measured poses, the original detector edge
  extension and the series-specific output spacing. Round 1 uses 11 phases,
  rounds 2–6 use 10. It writes only the full Priors under
  `<output-root>/native_prior/<series>/`. Keep these separate from iso GT.
* Remove `--series` for the whole round. Use `--list` to check the series,
  phase mapping and noise settings without reconstructing. The script reads
  both the full relative path and its round, including nested series.

For iso and native modes, `prior_image` is the noisy float32 volume and
`prior_image_clean` is the matching clean Ram-Lak reconstruction. Both support
TIFF and NIfTI. The clean projections are never modified. The polynomial is
applied only to the clean FDK output. A separate Ram-Lak FDK with zero detector
padding reconstructs the signed log-domain noise. The two outputs share the
same geometry and phase mapping.

### Parameters and reproducibility

The `prior_noise_*` columns of `settings/heart_only/roundN_heart_calibration.csv`
select NC_PG_1. The older `pg_*` and `corr_*` columns belong to earlier
experiments. NC_PG_1 shares only `noise_pedestal_adu` and `noise_ceiling_adu`
with the old detector parameters. The per-view CSV referenced by
`prior_noise_views_csv` contains incident net ADU, measured poses for native,
and the two phase schedules used to check the cycle mapping. Use the same
source geometry and metal crop as at calibration. Refit transmission factors
if the geometry or source attenuation changes.

1. For log line integral p and global view i, expected net signal is
   `I0[i] * exp(-p) * f ** clip(p / gate_log, 0, 1)**2`. Choose `iso_f` or
   `native_f` according to the grid. Each readout uses its own seed and the
   global view number. The Poisson–Gaussian samples use the measured seven-bin
   mixed-difference variance and row/column correlation curves.
2. Clip, round and subtract the pedestal. Smooth `log(B/A)/sqrt(2)` over
   detector Y and X only. Reconstruct the signed change D, then form
   `F = clean + fdk_gain * D` and `prior_image = clean + g * (F - clean)`.
   The final combined gain in the output metadata already includes g.
3. `iso_image_gain` and `native_image_gain` accept a positive fixed g,
   `fit`, or `projection_only` (g = 1). Only the ten previously calibrated
   native sequences carry their numeric gains. With `fit`, the script uses
   the union of the available heart masks and low-gradient 32 × 32 tissue
   patches on 12 fixed slices. It matches 0.30 and 0.60 mm high-pass MADs
   to the stored single noncontrast reference. No reference RAW is needed.
   Fewer than six usable slices or a boundary solution gives g = 1 and an
   explicit reason. Round 6 Control_1_7569 back has no annotated mask and
   uses `projection_only`. Missing masks for a requested fit are an error.
4. Find the actual g, its source, used Z indices, f, seeds and combined
   gain in `prior_noise_result` in `reconstruction_config.json` and the run
   manifest. Runtime fits leave the input CSVs untouched. For a fixed replay,
   copy the reported g into the matching profile's image gain column. A change
   to the noise row, view table or mask file metadata invalidates reuse.

## Calibrated heart reconstruction

Passing `settings/heart_only/roundN_heart_gt_settings.csv` selects the
`heart_iso0456449_bbox_v1` profile. All four entry points automatically read
the corresponding `roundN_heart_calibration.csv` next to the settings table,
including when intensity calibration is disabled. Its ROI center is in
zero-based native AHFP (Z,Y,X) indices. A single scale multiplies all three
source spacings. The scanner isocenter coincides with the center of the ROI.
Each full phase CT is metal-cropped in memory, converted to attenuation,
resampled to 0.456449 mm isotropic spacing and doubled along Y and X before
interpolated forward projection. Hann FDK reconstructs the symmetric-padded
projections directly onto (256,288,288) voxels at 0.456449 mm. The 0.2282245 mm
transverse pitch belongs to forward projection only.

The heart profile uses phases 01 through 10. The Round 1 source publication
identifies Phase 11 as an extra 95% RR reconstruction. With Phase 11 excluded,
the former terminal peak of the cycle mapping is assigned to the last retained
phase, Phase 10 (90% RR), matching the existing Round 2–6 simulation convention.
This is a scan synthesis convention. The cycle table supplies view indices at
the extrema. Every view must belong to exactly one nonempty phase group.

Masks use nearest-neighbor labels on the identical output grid. TIFF ImageJ
metadata records the physical spacing and the complete ZYX-index-to-scanner-XYZ
affine. NIfTI retains the project's ZYX array order and encodes the same affine
and millimeter units. The scanner origin is at the ROI center. GT includes a
source-validity mask. Use a fresh output root when migrating from the 11-phase
dataset to keep the two sets of files separate.

`fit_heart_geometry.py --help` describes how to refit a round from source
phase masks and a reference mask registered to the native Prior. The reference
mask is a ZYX ImageJ TIFF with the same crop, orientation and spacing in its
Info metadata. The v1 reference uses 12 reviewed manual contours in the
co-registered no-wire crop (z = 12…252), interpolated between slices.
Calibration rows report the reference and representative simulated bbox
lengths, requested and applied scale, per-axis residuals and margins. The
5 mm coverage margin applies to the union of annotated phases. Round 6
Control 1 back uses its reviewed manual envelope, including the full acquired
Z range. Its size estimates are provisional.

Run from the branch checkout root. CT volumes are not included; place them under
`data/pig/` or point `--round-root` to their location. Pass all paths explicitly. Reconstruction and GT require either
`--calibration-csv` or `--no-calibration`. Each Round has its own calibration
CSV; the `series` column selects a separate polynomial for each control/stent
series.

```powershell
python generate_round1_contrast_recon.py --round-root data/pig/AHFP-Round-2 --settings-csv settings/heart_only/round2_heart_gt_settings.csv --cycle-csv settings/heart_only/cycle.csv --calibration-csv settings/heart_only/round2_heart_calibration.csv --output-root outputs/round2_contrast_recon --list
python generate_round1_contrast_gt.py --round-root data/pig/AHFP-Round-2 --settings-csv settings/heart_only/round2_heart_gt_settings.csv --calibration-csv settings/heart_only/round2_heart_calibration.csv --recon-root outputs/round2_contrast_recon --output-root outputs/round2_contrast_gt --list
python generate_round1_contrast_gt_direct.py --round-root data/pig/AHFP-Round-2 --settings-csv settings/heart_only/round2_heart_gt_settings.csv --calibration-csv settings/heart_only/round2_heart_calibration.csv --recon-root outputs/round2_contrast_recon --output-root outputs/round2_contrast_gt_direct --list
python generate_round1_contrast_mask.py --round-root data/pig/AHFP-Round-2 --settings-csv settings/heart_only/round2_heart_gt_settings.csv --recon-root outputs/round2_contrast_recon --gt-root outputs/round2_contrast_gt --output-root outputs/round2_contrast_mask --list
```

Remove `--list` to generate data. Use the same settings and calibration CSVs
for reconstruction and either GT command. Full-view GT uses all scan angles
from its own phase. The prior uses the phase-mixed scan and each sparse
reconstruction uses only its assigned phase angles. Both FDK commands require
TIGRE and a CUDA GPU. Both commands use TIGRE's interpolated forward
projector and Hann-filtered FDK for the simulated data. This applies to
`prior_image`, the sparse phase reconstructions, and the full-view FDK GT.
Each detector pixel uses its normal ray sampling. The output configuration
records `projection_type=interpolated` and `fdk_filter=hann`. Use a fresh output
root to retain a previous reconstruction for comparison.

Direct GT converts each source CT to attenuation and resamples it on the CPU
with the same FOV, shifts, voxel spacing, and valid-mask rule. When a calibration
CSV is supplied, the polynomial is applied after resampling and exact zeros are
preserved. Use a separate output root for each GT method. Both GT commands
default to TIFF and accept `--output-format nii` or `--output-format both`.
To generate segmentation masks against direct GT, pass its output directory
as `--gt-root`.

In the original local workspace, prefix script and settings paths in these
examples with `get_data/`.

For legacy settings outside the calibrated heart profile, the optional `fov_source_pixels` CSV column sets the transverse physical FOV
in CSV-adjusted source voxel counts while `fov_output_pixels` keeps the output
matrix size fixed. For example, Round 5 Control 1 uses `300` source pixels on
a `256×256` output grid. Set `0` or omit the column for the original crop.
The requested FOV must fit within the unpadded detector width. Run the
reconstruction and GT with the same settings CSV so their grids match.

Source CT voxels equal to exactly `-2048 HU` are treated as missing data. They
are excluded from HU-to-attenuation conversion and are zero in the volumes
passed to TIGRE. Valid CT voxels are converted to attenuation before projection.
The calibration polynomial is applied to the reconstructed prior, sparse images,
and full-view GT after FDK, while exact-zero background remains zero. With
`--no-calibration`, no polynomial adjustment is applied. GT reconstruction is
zeroed outside the valid source sampling region. Each `phase_XX_gt` has a matching
`phase_XX_gt_valid_mask` in the selected format. Value 1 means every interpolation
source was valid and the voxel lies inside the output FOV; value 0 means it
must be excluded from supervised loss or image metrics. Both files share the
same shape and voxel spacing.

When settings or calibration change, regenerate reconstruction before GT.
The GT configuration records which method produced the outputs.

For segmentation labels, remove `--list` from the mask command. Only CT phases
with a matching `IMxxxxx_mask.nii.gz` are processed. The script preserves
integer class IDs, checks source CT/mask alignment and any existing GT or
reconstruction grid, and writes `phase_XX_mask.tif/.nii.gz`. For legacy settings, its default
resampling is linear interpolation of each foreground class followed by a
`0.5` score threshold; `--mask-resampling nearest` avoids interpolation, and
`polynomial`/`cubic` select cubic B-spline interpolation. This label threshold
does not affect the CT attenuation calibration described above.
