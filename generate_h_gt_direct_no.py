"""10 direct H-enhanced CT targets, no polynomial, no FDK, no added noise.

A target represents the mean attenuation within its gated phase. H_ISO_1 has
zero-mean temporal modulation at each anchor within each phase. Its nonzero
enhancement is beta times the original phase's masked contrast increment.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from generate_h_pair import G, SET, heart, recon, pg, h, read, write, digest, write_volume
from prior_h_projection import _read
from prior_h_transfer import crop
from generate_round1_contrast_gt_direct import configuration, gt_stems

MODEL = 'direct_H_ISO_1_phase_mean_no_polynomial_v1'


def source_target(hu, low, high, packed, beta):
    """Apply the same water level, clip and per-phase support as prior_h_projection.project."""
    mu = heart.TigreTool.hu_to_mu(hu)
    shape = high - low
    if (np.any(low < 0) or np.any(high > hu.shape) or np.any(shape <= 0)
            or packed.size != (int(np.prod(shape))+7)//8):
        raise ValueError('Invalid source mask coordinates or size')
    region = mu[crop(low, high)]
    mask = np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape).view(bool)
    extra = np.clip(region - np.float32(.020), 0, .020) * mask
    region += np.float32(beta) * extra
    return mu, int(np.count_nonzero(extra))


def phase_mean_error(z, groups):
    signal = z['modulation']
    if signal.shape != (600, 8) or not np.isfinite(signal).all():
        raise ValueError('Unexpected H temporal profile')
    avg = []
    for ph in heart.PHASES:
        ids = groups[ph]
        if not np.array_equal(ids, np.flatnonzero(z['phase'] == ph)):
            raise ValueError('Phase assignments differ from H')
        avg.append(signal[ids].mean(0, dtype=np.float64))
    err = float(np.max(np.abs(avg)))
    # H interpolates these eight weights linearly at each z. If a later calibration
    # loses the centering property, it must explicitly include that term in the GT.
    if err > 1e-10:
        raise ValueError('Non-centered H modulation. Re-evaluate the phase-mean target.')
    return err


def check_partner(directory, sig, spec, groups):
    """Check source, sampling, phase indices and H parameters, allowing distinct postprocessing."""
    if not directory.exists():
        return None
    cfg = read(directory/'reconstruction_config.json')
    if (cfg['settings'] != sig['settings'] or cfg['prior_noise']['contrast'] != spec
            or cfg['phase_view_indices'] != {str(ph): ids.tolist() for ph, ids in groups.items()}):
        raise ValueError('H input and direct target differ in geometry, source, views or enhancement')
    for stem in ['prior_image'] + [f'phase_{p:02d}_reconstruction' for p in heart.PHASES]:
        if not (directory/(stem+'.tif')).is_file():
            raise FileNotFoundError(directory/(stem+'.tif'))
        heart.check_partner(directory, stem)
    return str(directory)


def generate(dest, sig, settings, paths, z):
    if dest.exists():
        saved = read(dest/'gt_config.json')
        if any(saved.get(k) != v for k, v in sig.items()):
            raise FileExistsError(f'Different target in {dest}. Choose another output root.')
        for ph in heart.PHASES:
            for stem in gt_stems(ph):
                if digest(dest/(stem+'.tif')) != saved['sha256'][stem]:
                    raise IOError(f'Invalid existing GT output {dest}/{stem}')
        print('  Verified existing direct H targets')
        return
    partial = dest.with_name(dest.name+'.partial')
    partial.mkdir(exist_ok=False, parents=True)
    scan = heart.HeartScan(paths[1], settings)
    hashes, metrics = {}, {}
    for ph, path in paths.items():
        hu = _read(path, scan)
        valid = heart.validity_mask(hu, scan.grid, scan.spacing)
        mu, count = source_target(hu, z['high_lo'], z['high_hi'], z[f'high_p{ph}'], sig['beta'])
        del hu
        gt = scan.grid.sample(mu, scan.spacing, 1, np.float32)
        del mu
        gt[valid == 0] = 0
        if not np.isfinite(gt).all() or gt.min() < 0 or not np.any(valid):
            raise ValueError(f'Invalid direct GT at phase {ph}')
        for stem, image in zip(gt_stems(ph), (gt, valid)):
            hashes[stem] = write_volume(partial, stem, image)
        metrics[str(ph)] = dict(source_increment_voxels=count, valid_voxels=int(valid.sum()),
                                max_mu=float(gt.max()), above_065=int((gt>.065).sum()))
        print(f'  phase {ph:02d} enhanced source voxels={count} max_mu={gt.max():.6g}', flush=True)
        del gt, valid, image
    write(partial/'gt_config.json', dict(sig, sha256=hashes, phase_metrics=metrics))
    partial.rename(dest)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--round', type=int, choices=range(1, 7), required=True)
    cli.add_argument('--series', nargs='+', help='Full series name(s) or animal ID(s). Default: entire round.')
    cli.add_argument('--output-root', type=Path, required=True, help='Same root as generate_h_pair.py')
    cli.add_argument('--list', action='store_true', help='Check inputs only')
    args = cli.parse_args()
    n = args.round
    src = G.parent/'data'/'pig'/f'AHFP-Round-{n}'
    out = args.output_root.resolve()
    tgt = out/'gt_direct_no_h'/f'round{n}'
    table = SET/f'round{n}_heart_gt_settings.csv'
    cal = SET/f'round{n}_heart_calibration.csv'
    settings = recon.load_series_settings(table)
    chosen = recon.select_series(recon.discover_series(src), src, args.series)
    series = recon.configured_series(chosen, src, settings)
    if not series:
        raise ValueError('No matching CT series')
    report = []
    for directory, paths in series:
        rel = directory.relative_to(src).as_posix()
        st = settings[rel]
        groups = recon.phase_indices(SET/'cycle.csv', tuple(paths), max_phase=10)
        cfg = h.configure(pg.load_noise(cal, rel, 'iso', st, directory, projection_only=True),
                          cal, rel, directory, st)
        cfg.check_mapping(groups)
        spec = cfg.signature['contrast']
        sig = configuration(st, paths, 'tif', None)
        sig.update(gt_generation=MODEL, intensity_processing='mu_plus_masked_H_increment_then_trilinear',
                   polynomial_applied=False, added_grain=False, added_streaks=False,
                   case=spec['case'], series=spec['series'], beta=spec['beta'],
                   bundle_sha256=spec['sha256'], driver_sha256=digest(Path(__file__)),
                   view_indices={str(i): v.tolist() for i, v in groups.items()},
                   assignment='mean attenuation over the views in each phase')
        sig = json.loads(json.dumps(sig, allow_nan=False))
        partner = check_partner(out/'h_pair'/f'round{n}'/rel, sig, spec, groups)
        with np.load(spec['file'], allow_pickle=False) as z:
            err = phase_mean_error(z, groups)
            sig['max_abs_phase_mean_modulation'] = err
            print(spec['case'], rel, 'beta', spec['beta'], 'mean error', err, flush=True)
            if not args.list:
                generate(tgt/rel, sig, st, paths, z)
        report.append(dict(case=spec['case'], series=rel, beta=spec['beta'], partner=partner,
                           output_directory=str(tgt/rel), phase_count=10, mean_error=err))
    if not args.list and not args.series:
        write(tgt/'manifest.json', dict(round=n, gt_generation=MODEL, series=report))
    print('Checked' if args.list else 'Complete', len(report), 'series')


if __name__ == '__main__':
    main()
