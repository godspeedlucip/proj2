"""Verify current gt_direct/recon TIFFs and stage exact RSTAR4D scan pairs without copies."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import tifffile
from rstar_marvel.case import ViewTable
from rstar_marvel.windows import ShortScan, select_windows

ROOT = Path('/data1/liuyang/proj_2')
HEART = ROOT / 'prior/data/heart_main'
OLD = Path('/data2/liuyang/proj_2/rstar-stam-pida/data')
SPLIT = Path('/data2/liuyang/proj_2/rstar/data/heart_main_v1/scan_split.json')
GEN = ROOT / 'prior/gen_data/proj2'
sys.path.insert(0, str(GEN))
from utils.phase_mapping import build_projection_phase_mapping


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_read(path):
    return json.loads(path.read_text())


def check_slice(path, arr, z):
    with tifffile.TiffFile(path) as f:
        if tuple(f.series[0].shape) != tuple(arr.shape):
            raise ValueError(f'TIFF grid mismatch: {path}')
        value = f.pages[z].asarray()
    if not np.isfinite(value).all() or not np.array_equal(value, arr[z]):
        raise ValueError(f'TIFF/HDF5 voxel mismatch: {path}, z={z}')


def stage(output):
    split = json_read(SPLIT)
    if split != json_read(OLD / 'scan_split.json'):
        raise ValueError('Frozen parent data split differs from the original RSTAR4D scan split')
    owner = {identity: name for name, ids in split.items() for identity in ids}
    if len(owner) != sum(map(len, split.values())):
        raise ValueError('Scan split overlaps')
    rows = [json.loads(line) for line in (OLD / 'manifest.jsonl').read_text().splitlines() if line]
    if len(rows) != len(owner) or {r['case_id'] for r in rows} != set(owner):
        raise ValueError('Paired manifest does not cover exactly the scan split')
    output.mkdir(parents=True, exist_ok=True)
    recon_records = {}
    for rnd in range(1, 7):
        data = json_read(HEART / f'round{rnd}_contrast_recon/manifest.json')
        for row in data['series']:
            p = Path(row['output_directory'])
            recon_records[f'round{rnd}_{p.parent.name}_{p.name}'] = row
    result = []
    for row in rows:
        identity = row['case_id']
        round_name, animal, series = row['round'], row['biological_animal_id'], row['series']
        src = OLD / row['path']
        gt_dir = HEART / f'{round_name}_contrast_gt_direct' / animal / series
        rec_dir = HEART / f'{round_name}_contrast_recon' / animal / series
        recon = recon_records[identity]
        if recon['status'] != 'complete':
            raise ValueError(f'{identity}: incomplete recon')
        with h5py.File(src, 'r') as h5:
            meta = json.loads(h5.attrs['metadata_json'])
            labels = tuple(meta['phase_labels'])
            shape = tuple(h5['prior'].shape)
            if meta['target_kind'] != 'source_ct_resampling_v1' or meta['intensity_domain'] != 'calibrated_mu':
                raise ValueError(f'{identity}: wrong target or domain')
            if any(tuple(h5[key].shape) != (len(labels), *shape) for key in ('cbct','target','valid_mask')):
                raise ValueError(f'{identity}: TZYX shape mismatch')
            if labels != tuple(sorted(int(p) for p in recon['phase_files'])):
                raise ValueError(f'{identity}: phase order differs')
            if json_read(gt_dir / 'gt_config.json') != meta['original_gt_config'] or json_read(rec_dir / 'reconstruction_config.json') != meta['original_reconstruction_config']:
                raise ValueError(f'{identity}: current source configuration differs')
            if any(not Path(p).is_file() for p in recon['phase_files'].values()):
                raise ValueError(f'{identity}: missing source projection CT')
            z = shape[0] // 2
            check_slice(rec_dir / 'prior_image.tif', h5['prior'], z)
            for idx, label in enumerate(labels):
                # Read a single 2D slice of the HDF5, rather than loading a volume.
                for path, key in ((rec_dir / f'phase_{label:02d}_reconstruction.tif', 'cbct'),
                                  (gt_dir / f'phase_{label:02d}_gt.tif', 'target'),
                                  (gt_dir / f'phase_{label:02d}_gt_valid_mask.tif', 'valid_mask')):
                    with tifffile.TiffFile(path) as tf:
                        if tuple(tf.series[0].shape) != shape:
                            raise ValueError(f'{path}: shape mismatch')
                        image = tf.pages[z].asarray()
                    if not np.isfinite(image).all() or not np.array_equal(image, h5[key][idx,z]):
                        raise ValueError(f'{path}: slice differs from paired HDF5')
            settings = recon['settings']
            cycle = Path(meta['original_reconstruction_config']['cycle_csv']['path'])
            if sha(cycle) != meta['original_reconstruction_config']['cycle_csv']['sha256']:
                raise ValueError(f'{identity}: acquisition cycle changed')
            n = settings['n_projections']
            mapping = build_projection_phase_mapping(cycle, len(labels), min_phase=settings['min_phase'],
                max_phase=settings['max_phase'], phase_labels=labels, n_projections=n,
                angle_span_deg=settings['angle_span_deg'])
            view_labels = [r.phase_label for r in mapping]
            angles = [np.deg2rad(r.angle_deg) for r in mapping]
            # Synthetic acquisition uses ordered equally spaced views. No physical scan duration is given.
            # A constant nominal time scale preserves all selected indices and 12 equal-time bins.
            view = ViewTable(range(n), np.arange(n,dtype=float), angles, view_labels,
                             time_source='simulated_uniform_view_clock_nominal_not_measured_seconds')
            short = ShortScan.centered_cone(settings['n_detector_cols']*settings['d_detector_col_mm'],settings['dsd_mm'])
            windows = select_windows(view, short, labels)
            if any(w.status != 'ok' for w in windows):
                raise ValueError(f'{identity}: incomplete acquisition-time windows')
            dest = output / 'cases' / identity / 'paired.h5'
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if not os.path.samefile(src,dest):
                    raise ValueError(f'{dest}: not the verified source inode')
            else:
                os.link(src,dest)
            result.append({'case_id':identity, 'biological_animal_id':animal, 'split':owner[identity],
                'paired_h5':str(dest), 'paired_sha256':row['sha256'], 'phase_labels':labels,
                'shape_zyx':shape, 'spacing_zyx_mm':meta['output_spacing_zyx_mm'],
                'recon':recon, 'cycle_path':str(cycle), 'view_labels':view_labels,
                'view_angles_rad':angles, 'time_source':view.time_source,
                'windows':[asdict(w) for w in windows]})
        print(f'{len(result)}/{len(rows)} {identity} T{len(labels)} {owner[identity]} verified',flush=True)
    audit={'source':str(HEART),'original_split':str(SPLIT),'split_sha256':sha(SPLIT),
           'scan_counts':{k:len(v) for k,v in split.items()},
           'phase_counts':{k:sum(len(r['phase_labels']) for r in result if r['split']==k) for k in split},
           'validation':'all TZYX shapes, source configs/cycle hash, each prior/sparse/GT/valid-mask center slice, all view windows; hardlinks to existing exact paired HDF5s',
           'cases':result}
    tmp=output/'inventory.json.tmp'
    tmp.write_text(json.dumps(audit,indent=2,allow_nan=False))
    tmp.replace(output/'inventory.json')
    (output/'scan_split.json').write_bytes(SPLIT.read_bytes())
    print('Complete',audit['scan_counts'],audit['phase_counts'],flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    stage(parser.parse_args().output)
