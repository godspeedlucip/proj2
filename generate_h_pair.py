"""Generate the H full Prior and gated FDK from shared views, in a dedicated output tree.

Run from get_data in the 4dgs environment. This opt-in experiment reuses H's full-view
gains; they have not been independently fitted on sparse phases. Does not change the
ordinary reconstruction or GT entry points. Phase numbers are one-based.
"""
import argparse
from copy import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import cv2
import tifffile

HERE = Path(__file__).resolve().parent
G = HERE if (HERE / 'prior_h.py').is_file() else next(
    p / 'get_data' for p in HERE.parents if (p / 'get_data' / 'prior_h.py').is_file())
sys.path.insert(0, str(G))
import generate_round1_contrast_recon as recon
import heart_grid as heart
import prior_noise as pg
import prior_h as h
from prior_h_projection import project
from prior_h_transfer import crop, residual, prepare_bank
from prior_contrast import _read_bank
from series_calibration import load_series_calibration, apply_reconstruction_calibration

SET = G / 'settings' / 'heart_only'
STEMS = ['prior_image', 'prior_image_clean', 'prior_noise_streak', 'prior_noise_grain']
PHASE_NAMES = [f'phase_{p:02d}_reconstruction' for p in heart.PHASES]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, record):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**22), b''):
            result.update(chunk)
    return result.hexdigest()


def replay(scan, paths, groups, poly, cfg):
    """Repeat the existing H checks, retaining its projections until all FDKs are done."""
    spec = cfg.signature['contrast']
    model = read(Path(spec['config']))
    with np.load(spec['file'], allow_pickle=False) as zf:
        z = dict(zf)
    meta = json.loads(str(z['spec']))
    if not np.array_equal(np.poly1d(meta['poly']).c, poly.c):
        raise ValueError('Changed H calibration polynomial')
    bank = _read_bank(spec)
    old_threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        dynamic, old, material = project(scan, paths, groups, z, meta, bank, np.asarray(model['shift'], 'f4'))
        path = material[(slice(None),) + crop(z['roi_start'], z['roi_stop'])].copy()
        if not np.allclose(path.max(2), z['row_max'], rtol=0, atol=1e-5):
            raise ValueError('Changed H contrast support')
        region, delta, error = residual(z, dynamic, old, path, model['transfer'], prepare_bank(bank))
        del old, path
    finally:
        cv2.setNumThreads(old_threads)
    original = apply_reconstruction_calibration(pg._ram_lak(dynamic, scan, noise=False), poly)
    # This call modifies dynamic in place to include H enhancement before adding streaks.
    full = h.calibrated_lines(dynamic, material, region, delta, spec['beta'], spec['alpha'])
    del material, delta
    grain = pg.noise_stack(full, cfg)  # once per scan, seeded by global projection index
    full -= dynamic  # retain signed streak contribution, not the sum
    volumes, stats = components(scan, dynamic, full, grain, poly, cfg)
    stats.update(h._check_levels(original, volumes['prior_image_clean'], volumes['prior_noise_streak'],
                                 volumes['prior_image'], z, spec['fields']))
    if not np.isclose(stats['grain_sd'], float(spec['fields']['grain_sd']), rtol=2e-5, atol=1e-10):
        raise ValueError('Prior grain mismatch')
    stats.update(max_projection_error=error, model=h.MODEL, case=spec['case'], beta=spec['beta'],
                 alpha=spec['alpha'], f=cfg.factor, g=cfg.image_gain, matched=spec['matched'],
                 flags=spec['fields']['flags'])
    yield 0, volumes, stats
    del original, volumes, z
    for p in heart.PHASES:
        ids = groups[p]
        subset = copy(scan)
        subset.angles = np.ascontiguousarray(scan.angles[ids])
        vols, metrics = components(subset, dynamic[ids], full[ids], grain[ids], poly, cfg)
        yield p, {f'phase_{p:02d}_reconstruction': vols['prior_image']}, metrics
        del vols


def components(scan, anatomy, streak, grain, poly, cfg):
    if len(scan.angles) != len(anatomy) or anatomy.shape != grain.shape or grain.shape != streak.shape:
        raise ValueError('Detector stacks and angle subset do not match')
    base = apply_reconstruction_calibration(pg._ram_lak(anatomy, scan, noise=False), poly)
    a = pg._ram_lak(streak, scan, noise=False)
    addition = pg._ram_lak(grain, scan, noise=True)
    total, info = pg.combine(base, addition, cfg)
    g = total - base
    final = base + a + g
    if not np.isfinite(final).all():
        raise ValueError('Nonfinite H reconstruction')
    info.update(views=len(scan.angles), streak_sd=float(a.std(dtype='f8')), grain_sd=float(g.std(dtype='f8')),
                clean_sd=float(base.std(dtype='f8')), min=float(final.min()), max=float(final.max()))
    volumes = dict(prior_image=final, prior_image_clean=base, prior_noise_streak=a, prior_noise_grain=g)
    return volumes, info


def write_volume(dest, name, data):
    heart.save_volume(data, dest, name, 'tif')
    heart.check_partner(dest, name)
    path = dest / (name + '.tif')
    if not np.array_equal(tifffile.memmap(path, mode='r'), data):
        raise IOError(f'TIFF readback mismatch: {path}')
    return digest(path)


def verified(dest, signature):
    marker = dest / 'reconstruction_config.json'
    if not marker.is_file():
        return False
    saved = read(marker)
    if any(saved.get(k) != v for k, v in signature.items()):
        return False
    checks = saved.get('sha256', {})
    for name in STEMS + PHASE_NAMES:
        path = dest / (name + '.tif')
        if not path.is_file() or checks.get(name) != digest(path):
            return False
    return True

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round', type=int, required=True, choices=range(1, 7))
    parser.add_argument('--series', nargs='+', help='Full relative series key(s); omit to process this round.')
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--list', action='store_true', help='Check configuration without generating any data.')
    args = parser.parse_args()
    n = args.round
    source = G.parent / 'data' / 'pig' / f'AHFP-Round-{n}'
    table = SET / f'round{n}_heart_gt_settings.csv'
    calibration = SET / f'round{n}_heart_calibration.csv'
    cycle = SET / 'cycle.csv'
    settings = recon.load_series_settings(table)
    selected = recon.select_series(recon.discover_series(source), source, args.series)
    if not selected:
        raise ValueError('No selected CT series')
    series = recon.configured_series(selected, source, settings)
    output = args.output_root.resolve() / 'h_pair' / f'round{n}'
    manifest = {'round': n, 'profile': 'H_ISO_1_shared_gated_v1', 'series': []}
    for directory, paths in series:
        rel = directory.relative_to(source).as_posix()
        st = settings[rel]
        poly, _, _, details = load_series_calibration(calibration, rel)
        groups = recon.phase_indices(cycle, tuple(paths), max_phase=10)
        raw = pg.load_noise(calibration, rel, 'iso', st, directory, projection_only=True)
        cfg = h.configure(raw, calibration, rel, directory, st)
        cfg.check_mapping(groups)
        if not np.array_equal(np.sort(np.concatenate(list(groups.values()))), np.arange(600)):
            raise ValueError('Incomplete or overlapping phase views')
        case = cfg.signature['contrast']['case']
        print(case, rel, 'H + gated FDK', [len(groups[p]) for p in heart.PHASES], flush=True)
        if args.list:
            continue
        dest = output / rel
        sign = recon.configuration_signature(st, cycle, calibration, 'tif', details['calibration_sha256'], cfg)
        sign.update(phase_source='H_ISO_1_shared_gated_v1', phase_fdk_filter='ram_lak',
                    phase_gain='Full-view H coefficients, no independent phase fitting',
                    phase_view_indices={str(k): v.tolist() for k, v in groups.items()},
                    driver_sha256=digest(Path(__file__)), pg_sha256=digest(G/'prior_noise.py'))
        sign = json.loads(json.dumps(sign, allow_nan=False))
        if verified(dest, sign):
            print('  verified existing output', flush=True)
        else:
            if dest.exists():
                raise FileExistsError(f'{dest} exists with incomplete or different settings. Choose a fresh output root.')
            partial = dest.with_name(dest.name+'.partial')
            partial.mkdir(exist_ok=False, parents=True)
            scan = heart.HeartScan(paths[1], st)
            metrics, hashes = {}, {}
            start = time.monotonic()
            for phase, volumes, info in replay(scan, paths, groups, poly, cfg):
                metrics[str(phase)] = info
                for name, data in volumes.items():
                    hashes[name] = write_volume(partial, name, data)
                print(f'  {phase:02d} views={info["views"]} streak={info["streak_sd"]:.7g} '
                      f'grain={info["grain_sd"]:.7g} elapsed={time.monotonic()-start:.1f}s', flush=True)
                del volumes, data
            if set(hashes) != set(STEMS + PHASE_NAMES):
                raise RuntimeError('Missing volumes')
            write(partial / 'reconstruction_config.json', dict(sign, prior_noise_result=metrics.pop('0'),
                  phase_metrics=metrics, sha256=hashes))
            partial.rename(dest)
        manifest['series'].append(dict(case=case, series=rel, directory=str(dest), status='complete'))
        # Keep subset runs separate so resuming one series does not replace a whole-round report.
        if not args.series:
            write(output / 'manifest.json', manifest)
    print('Checked' if args.list else 'Complete', len(series), 'series', flush=True)


if __name__ == '__main__':
    main()
