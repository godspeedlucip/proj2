"""Match a cardiac prior's detector noise to the real 600-view scan."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import tifffile
from scipy import ndimage

from generate_round1_contrast_recon import calibrated_volume, load_series_settings, phase_indices
from generate_pig_first_phase_prior import reconstruct_prior
from series_calibration import apply_reconstruction_calibration, load_series_calibration
from utils.tool import TigreTool

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data' / '真实数据' / 'astra_to_fdk'
SETTINGS = Path(__file__).resolve().parent / 'settings' / 'heart_only'
CASE = 'Control_2_7556/Heart_with_contrast_back'
EDGES = np.array([250, 500, 1000, 2000, 4000, 8000, 16000])


def measured_geometry(directory, n):
    def read(name):
        a = np.fromfile(directory / (name + '_h.raw'), dtype='<f4')
        if a.shape != (n,) or not np.isfinite(a).all():
            raise ValueError(f'Invalid per-view geometry in {name}_h.raw')
        return a

    angle = read('angles')
    rotation = np.zeros((n, 3), dtype=np.float32)
    rotation[:, 0] = -np.deg2rad(read('theta'))
    return angle - angle[0], dict(
        DSO=read('sod'), DSD=read('sdd'),
        offDetector=np.column_stack([read('voffset'), read('uoffset')]) * .308,
        rotDetector=rotation,
    )


def nominal_geometry(series, settings):
    first = nib.load(str(series / 'IM00001_ct.nii.gz'))
    spacing = np.asarray(first.header.get_zooms()[:3]) * settings.voxel_spacing_multiplier
    geo = TigreTool.build_tigre_geometry(first.shape, spacing, settings.n_detector,
                                         settings.d_detector_mm, settings.dso_mm, settings.dsd_mm)
    geo.offOrigin = np.array([0, (settings.shift_up_voxels - settings.shift_down_voxels) * spacing[1],
                              (settings.shift_left_voxels - settings.shift_right_voxels) * spacing[2]],
                             dtype=np.float32)
    return geo


def make_projections(path, series, settings, cycle_csv, angles, measured):
    paths = {int(p.name[2:7]): p for p in sorted(series.glob('IM?????_ct.nii.gz'))}
    groups = phase_indices(cycle_csv, tuple(sorted(paths)), n_projections=len(angles),
                           angle_span_deg=settings.angle_span_deg, min_phase=settings.min_phase,
                           max_phase=settings.max_phase)
    base = nominal_geometry(series, settings)
    proj = np.lib.format.open_memmap(path, mode='w+', dtype='float32',
                                     shape=(len(angles), *settings.n_detector))
    for phase, indices in groups.items():
        image = nib.load(str(paths[phase]))
        spacing = np.asarray(image.header.get_zooms()[:3]) * settings.voxel_spacing_multiplier
        if tuple(image.shape) != tuple(base.nVoxel) or not np.allclose(spacing, base.dVoxel):
            raise ValueError(f'Inconsistent source grid in {paths[phase]}')
        mu = calibrated_volume(np.asanyarray(image.dataobj), np.poly1d([1., 0.]), 0., 0.,
                               apply_air_threshold=False)
        geo = copy.deepcopy(base)
        for key, values in measured.items():
            setattr(geo, key, values[indices].copy())
        proj[indices] = TigreTool.project_tigre(mu, geo, angles[indices])
        del mu, image
        print(f'Projected phase {phase} ({len(indices)} views)', flush=True)
    proj.flush()


def robust_sd(values):
    median = np.median(values, axis=(-2, -1), keepdims=True)
    return 1.4826 * np.median(np.abs(values - median), axis=(-2, -1))


def adjacent_correlation(values, axis):
    centered = values - np.median(values, axis=(-2, -1), keepdims=True)
    limit = 3 * np.maximum(1, robust_sd(values))[..., None, None]
    data = np.moveaxis(np.clip(centered, -limit, limit), axis, -1)
    first, second = data[..., :-1], data[..., 1:]
    denom = np.sqrt(np.sum(first**2, axis=(-2, -1)) * np.sum(second**2, axis=(-2, -1)))
    return np.sum(first * second, axis=(-2, -1)) / np.maximum(1, denom)


def block_observations(image):
    # Fixed detector crop and block dimensions match the original real-data measurement.
    a = image[33:433, 36:612].astype(np.float32).reshape(25, 16, 36, 16).transpose(0, 2, 1, 3)
    low, median, high = np.percentile(a, [10, 50, 90], axis=(-2, -1))
    mixed = np.diff(np.diff(a, axis=-1), axis=-2) / 2
    # Orthogonal second differences suppress smoothly varying anatomy for the lag-one proxy.
    rho_y = adjacent_correlation(np.diff(a, n=2, axis=-1), -2)
    rho_x = adjacent_correlation(np.diff(a, n=2, axis=-2), -1)
    return np.stack([median, (high-low)/np.maximum(median, 1), robust_sd(mixed),
                     rho_y, rho_x], axis=-1).reshape(-1, 5)


def summarize_blocks(observations):
    data = np.concatenate(observations)
    result = []
    for low, high in zip(EDGES[:-1], EDGES[1:]):
        q = data[(data[:, 0] >= low) & (data[:, 0] < high)]
        if len(q) < 16:
            raise ValueError(f'Insufficient calibration coverage between {low} and {high} ADU')
        flat = q[q[:, 1] <= np.quantile(q[:, 1], .25)]
        median, _, sigma, ry, rx = np.median(flat, axis=0)
        result.append([median, sigma, ry, rx, len(flat)])
    return np.asarray(result)


def exposure_ratios(source, n):
    import pydicom
    folder = source / 'cardiac_cycles_prior_fdk_preserved_headers' / 'Prior' / 'projections_dicom'
    exposures = np.full(n, np.nan)
    for path in folder.glob('*.dcm'):
        index = int(path.name.split('_', 1)[0])
        if not 0 <= index < n or np.isfinite(exposures[index]):
            raise ValueError(f'Unexpected exposure record: {path.name}')
        d = pydicom.dcmread(str(path), stop_before_pixels=True,
                            specific_tags=['XRayTubeCurrent', 'ExposureTime'])
        exposures[index] = float(d.XRayTubeCurrent) * float(d.ExposureTime) / 1000
    if not np.all(np.isfinite(exposures) & (exposures > 0)):
        raise ValueError('Incomplete DICOM exposure records')
    return exposures / np.median(exposures)


def variance_at(signal, knots, sigmas, pedestal):
    # Piecewise linear variance; continue the end slopes outside the measured bins.
    var = sigmas**2
    result = np.interp(signal, knots, var).astype(np.float32)
    for idx, neighbour, side in [(0, 1, -1), (-1, -2, 1)]:
        slope = (var[idx] - var[neighbour]) / (knots[idx] - knots[neighbour])
        dist = np.maximum(0, (signal-knots[idx]) * side) * side
        result += max(0, slope) * dist
    # Below the first anchor preserve at least its shot-noise scaling down to the pedestal.
    return np.maximum(result, var[0]*np.clip((signal-pedestal)/(knots[0]-pedestal), 0, 1))


def correlate_axis(noise, rho, axis):
    # Unit-variance three-tap filter [w, 1, w] at slowly varying local intensities.
    w = rho / (1 + np.sqrt(1 - 2*rho*rho))
    neighbours = np.take(noise, np.maximum(np.arange(noise.shape[axis])-1, 0), axis=axis)
    neighbours += np.take(noise, np.minimum(np.arange(noise.shape[axis])+1, noise.shape[axis]-1), axis=axis)
    return (noise + w*neighbours) / np.sqrt(1 + 2*w*w)


def make_noisy(expected, knots, sigma, ry, rx, seed, index, pedestal, maximum):
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(index)]))
    noise = rng.standard_normal(expected.shape, dtype=np.float32)
    rho = []
    for axis, values in enumerate([ry, rx]):
        local = np.interp(expected, knots, np.clip(values, 0, .70)).astype(np.float32)
        noise = correlate_axis(noise, local, axis)
        rho.append(local)
    std = np.sqrt(variance_at(expected, knots, sigma, pedestal) / ((1-rho[0])*(1-rho[1])))
    return np.rint(np.clip(expected + std*noise, pedestal+1, maximum)).astype(np.uint16)


def projection_model(ideal, source, scratch, seed):
    n = len(ideal)
    train = np.arange(0, n, 10)
    valid = set(range(5, n, 10))
    real_train, real_valid = [], []
    minimum, maximum = np.iinfo(np.uint16).max, 0
    with tifffile.TiffFile(source / 'proj_quality_check.tif') as stack:
        if len(stack.pages) != n or tuple(stack.pages[0].shape) != tuple(ideal.shape[1:]):
            raise ValueError('Real and simulated detector dimensions must agree')
        for i, page in enumerate(stack.pages):
            raw = page.asarray()
            minimum = min(minimum, int(raw.min()))
            maximum = max(maximum, int(raw.max()))
            if i % 10 == 0:
                real_train.append(block_observations(raw))
            elif i in valid:
                real_valid.append(block_observations(raw))
    target = summarize_blocks(real_train)
    reference = summarize_blocks(real_valid)
    pedestal = int(minimum) - 10
    ratios = exposure_ratios(source, n)
    # Effective bright-field proxy in digital units; no flat-field photon calibration is available.
    incident = (maximum - pedestal) * ratios
    def expected(i):
        return (pedestal + incident[i]*np.exp(-ideal[i])).astype(np.float32)

    base = summarize_blocks([block_observations(np.rint(np.minimum(maximum, expected(i)))) for i in train])
    knots = target[:, 0]
    sigmas = np.sqrt(np.maximum(0, target[:, 1]**2-base[:, 1]**2))
    ry, rx = target[:, 2].copy(), target[:, 3].copy()
    # Fit the measured outputs of the same block estimator, including input CT texture and digitization.
    for iteration in range(3):
        measured = summarize_blocks([
            block_observations(make_noisy(expected(i), knots, sigmas, ry, rx, seed, i, pedestal, maximum))
            for i in train
        ])
        sigmas *= np.clip(target[:, 1]/np.maximum(measured[:, 1], .01), .75, 1.25)
        ry = np.clip(ry + target[:, 2]-measured[:, 2], 0, .70)
        rx = np.clip(rx + target[:, 3]-measured[:, 3], 0, .70)
    logs = []
    for name in ('clean', 'noisy'):
        logs.append(np.lib.format.open_memmap(scratch/(name+'_log.npy'), mode='w+',
                                              dtype='float32', shape=ideal.shape))
    held_clean, held_noisy = [], []
    at_floor = at_ceiling = 0
    for i in range(n):
        mean = expected(i)
        clean = np.rint(np.clip(mean, pedestal+1, maximum)).astype(np.uint16)
        noisy = make_noisy(mean, knots, sigmas, ry, rx, seed, i, pedestal, maximum)
        at_floor += int(np.count_nonzero(noisy <= pedestal+1))
        at_ceiling += int(np.count_nonzero(noisy == maximum))
        for log, raw in zip(logs, (clean, noisy)):
            log[i] = -np.log(np.maximum(raw.astype(np.float32)-pedestal, 1)/65535.)
        if i in valid:
            held_clean.append(block_observations(clean))
            held_noisy.append(block_observations(noisy))
        if i % 150 == 0:
            print(f'Noise forward model: view {i}/{n}', flush=True)
    for log in logs:
        log.flush()
    metadata = dict(seed=seed, calibration_views=train.tolist(), validation_views=sorted(valid),
                    real_raw_min=minimum, real_raw_max=maximum, log_pedestal=pedestal,
                    incident_proxy='(real maximum - log pedestal) * relative DICOM mAs',
                    exposure_ratio_range=[float(ratios.min()), float(ratios.max())],
                    noise_model='Signal-dependent Gaussian in digital intensity before log, separable 3-tap correlation',
                    knots_adu=knots.tolist(), fitted_mixed_difference_sigmas=sigmas.tolist(),
                    fitted_row_lag1=ry.tolist(), fitted_column_lag1=rx.tolist(),
                    low_clamp_fraction=at_floor/ideal.size, upper_clip_fraction=at_ceiling/ideal.size,
                    estimator='16x16 patches, lowest (P90-P10)/median quartile per bin; median 1.4826 MAD of 2x2 mixed differences divided by 2. Lag-one correlations use second differences in the orthogonal direction.')
    return logs, metadata, (target, reference, summarize_blocks(held_clean), summarize_blocks(held_noisy))


def tissue_texture(vol, center, spacing):
    z, y, x = center
    dz, dy, dx = spacing
    # Reuse the physically matched regions in the previous comparison, keeping the smoothing explicit.
    axis = (np.arange(25)-12)*.55
    yy, xx = np.meshgrid(y+axis/dy, x+axis/dx, indexing='ij')
    presmoothed, native = [], []
    for zi in np.rint(z+np.arange(-3, 4)*.875/dz).astype(int):
        a = vol[zi]
        for sigma, dest in ((0, native), (.55, presmoothed)):
            src = ndimage.gaussian_filter(a, (sigma/dy, sigma/dx)) if sigma else a
            tile = ndimage.map_coordinates(src, [yy, xx], order=1)
            residual = (tile - ndimage.gaussian_filter(tile, 1.5/.55))[4:-4, 4:-4]
            dest.append(float(robust_sd(residual)))
    return {'presmoothed_mad': float(np.median(presmoothed)), 'unsmoothed_mad': float(np.median(native)),
            'center_zyx': list(center)}


def write_preview(path, volumes, xy_spacing):
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib.font_manager import FontProperties, findfont
    width = 300
    canvas = Image.new('RGB', (982, 691), 'white')
    draw = ImageDraw.Draw(canvas)
    font_path = findfont(FontProperties(family=['Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans']))
    def font(size):
        return ImageFont.truetype(font_path, size)
    titles = ('模拟 · 干净基线', '模拟 · 投影域加噪', '真实 · 心脏参考')
    centers = ((233, 95, 85), (233, 95, 85), (64, 86, 114))
    draw.text((20, 6), '上排视野 120 mm，灰度窗 0.009–0.039　｜　下排放大框内 24 mm，灰度窗 0.016–0.028',
              font=font(17), fill='#25343b')
    for col, (vol, dx, title, center) in enumerate(zip(volumes, xy_spacing, titles, centers)):
        left = 20 + 322*col
        z, y, x = center
        draw.text((left, 42), title, font=font(17), fill='#25343b')
        for cy, cx, span, lo, hi, top in [(127.5, 127.5, 120, .009, .039, 71), (y, x, 24, .016, .028, 378)]:
            offsets = ((np.arange(width)+.5)/width - .5)*span/dx
            yy, xx = np.meshgrid(cy+offsets, cx+offsets, indexing='ij')
            plane = ndimage.map_coordinates(vol[z], [yy, xx], order=1, mode='nearest')
            pixels = (255*np.clip((plane-lo)/(hi-lo), 0, 1)).astype(np.uint8)
            canvas.paste(Image.fromarray(pixels), (left, top))
            if span == 120:
                bx = left + width*(.5+(x-cx)*dx/span)
                by = top + width*(.5+(y-cy)*dx/span)
                half = width*12/span
                draw.rectangle((bx-half, by-half, bx+half, by+half), outline='#61e6c3', width=2)
    canvas.save(path)


def write_results(output, scratch, ideal, source, settings, angles, measured, seed):
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    series = ROOT/'data/pig/AHFP-Round-1'/CASE
    poly, _, _, _ = load_series_calibration(SETTINGS/'round1_heart_calibration.csv', CASE)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.noise_work_') as folder:
        stage = Path(folder)/'publish'
        stage.mkdir()
        logs, info, tables = projection_model(ideal, source, scratch, seed)
        info.update(case=CASE, source=str(source), geometry='measured S1 for Ax and FDK; original simulation ROI and phase mapping',
                    filter='hann', dowang=False, calibration_coefficients=poly.coeffs.tolist())
        with (stage/'noise_validation.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['dataset', 'low_adu', 'high_adu', 'median_adu', 'highpass_mad_adu',
                             'row_lag1_proxy', 'column_lag1_proxy', 'patches'])
            for label, table in zip(('real_fit', 'real_heldout', 'sim_clean_heldout', 'sim_noisy_heldout'), tables):
                for low, high, row in zip(EDGES[:-1], EDGES[1:], table):
                    writer.writerow([label, low, high, *row[:-1], int(row[-1])])
        real = tifffile.memmap(source/'recon_quality_check_heart_fov137p14_right20pct.tif')
        info['tissue_texture'] = {'real': tissue_texture(real, (64, 86, 114), (.875, 120*.8/.7/256, 120*.8/.7/256))}
        for name, log in zip(('clean', 'noisy'), logs):
            image, spacing = reconstruct_prior(
                log, nominal_geometry(series, settings), angles, TigreTool(),
                padding_row_pixels=settings.padding_row_pixels, padding_col_pixels=settings.padding_col_pixels,
                fov_output_transverse_pixels=settings.fov_output_pixels, fov_source_pixels=settings.fov_source_pixels,
                fov_mask_diameter_shrink_pixels=settings.fov_mask_shrink_pixels, measured_geometry=measured)
            image = apply_reconstruction_calibration(image, poly)
            if not np.isfinite(image).all():
                raise ValueError(f'Nonfinite values in {name} reconstruction')
            filename = stage/('prior_'+name+'_hann.tif')
            tifffile.imwrite(filename, image, imagej=True, resolution=(1/spacing[2], 1/spacing[1]),
                             metadata={'axes':'ZYX', 'unit':'mm', 'spacing':spacing[0]})
            stored = tifffile.memmap(filename)
            if stored.shape != image.shape or not np.array_equal(stored, image):
                raise RuntimeError(f'Invalid saved volume {filename}')
            info['tissue_texture'][name] = tissue_texture(image, (233, 95, 85), spacing)
            info['shape_zyx'] = list(image.shape)
            info['spacing_zyx_mm'] = list(map(float, spacing))
            del image, stored
            print('Verified', filename.name, flush=True)
        clean, noisy = [tifffile.memmap(stage/('prior_'+s+'_hann.tif')) for s in ('clean', 'noisy')]
        delta = np.asarray(noisy)-np.asarray(clean)
        info['paired_rms'] = float(np.sqrt(np.mean(delta**2, dtype=np.float64)))
        if not info['paired_rms'] > 0:
            raise RuntimeError('Noise produced identical reconstructions')
        write_preview(stage/'noise_comparison.png', (clean, noisy, real),
                      (spacing[2], spacing[2], 120*.8/.7/256))
        del clean, noisy, delta
        (stage/'run.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
        stage.rename(output)
    print('Saved', output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/round1_noise_matched'/CASE)
    parser.add_argument('--seed', type=int, default=20261207)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    settings = load_series_settings(SETTINGS/'round1_heart_gt_settings.csv')[CASE]
    angles, measured = measured_geometry(args.source, settings.n_projections)
    series = ROOT/'data/pig/AHFP-Round-1'/CASE
    with tempfile.TemporaryDirectory(prefix='cardiac_detector_noise_') as folder:
        scratch = Path(folder)
        make_projections(scratch/'ideal.npy', series, settings, SETTINGS/'cycle.csv', angles, measured)
        ideal = np.load(scratch/'ideal.npy', mmap_mode='r')
        write_results(args.output, scratch, ideal, args.source, settings, angles, measured, args.seed)
        del ideal


if __name__ == '__main__':
    main()
