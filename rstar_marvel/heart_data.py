"""Bounded, scan-disjoint heart_main data preparation on the original scanner grid.

Keep the verified HDF5 projections and paired gt_direct data as immutable hardlinks.
Cache multiple deterministic random spatial patches per scan, not whole 12xT volumes.
The scanner geometry and FDK weighting remain those of the source reconstructions.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import random
import shutil
import time

import h5py
import numpy as np

from .bridge import Grid
from .cache import CachedCase, _json
from .case import ViewTable
from .host import sha256
from .prepare import Calibration, sum_error
from .tigre_fdk import TigreFDK
from .windows import ShortScan, select_windows


def choose_regions(mask, shape, count, seed, case_id, minimum=.5):
    if len(mask.shape) != 4 or len(shape) != 3 or any(k <= 0 or k > n for k,n in zip(shape,mask.shape[1:])):
        raise ValueError('Patch shape is incompatible with the actual scan grid')
    if count < 1 or not 0 < minimum <= 1:
        raise ValueError('Invalid patch count or validity requirement')
    rng=random.Random(f'{seed}:{case_id}:spatial-patch-bank')
    regions=[]
    for _ in range(max(512,count*128)):
        origin=tuple(rng.randrange(n-k+1) for n,k in zip(mask.shape[1:],shape))
        if origin in regions: continue
        sub=tuple(slice(s,s+k) for s,k in zip(origin,shape))
        valid=np.asarray(mask[(slice(None),*sub)],dtype=bool)
        if valid.mean()>=minimum and all(v.any() for v in valid):
            regions.append(origin)
            if len(regions)==count:return regions
    raise ValueError(f'{case_id}: could not draw {count} distinct valid crops')


def _stat(path):
    st=Path(path).stat()
    return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]


def _read(path): return json.loads(Path(path).read_text())


def build_bank(paired, projection, output, *, patch_shape, count, seed, case_id, min_valid_fraction=.5):
    """Generate original-grid FDK/PAR patches once; one fixed-filter pass per acquisition window."""
    paired,projection,output=map(Path,(paired,projection,output))
    recipe={'case_id':case_id,'patch_shape':list(patch_shape),'count':count,'seed':seed,
            'min_valid_fraction':min_valid_fraction,'paired_stat':_stat(paired),'projection_stat':_stat(projection)}
    if output.is_dir():
        bank=_read(output/'bank.json')
        if bank['recipe']!=recipe:
            raise ValueError(f'{case_id}: cached patch bank has a different recipe/source')
        return bank
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.with_name(output.name+'.partial')
    if temp.exists():
        # This directory contains only this scan's unpublished cache from an interrupted attempt.
        shutil.rmtree(temp)
    temp.mkdir()
    started=time.perf_counter()
    print(f'CACHE START {case_id} patches={count}',flush=True)
    with h5py.File(paired,'r') as f, h5py.File(projection,'r') as p:
        meta=json.loads(f.attrs['metadata_json']); s=meta['original_reconstruction_config']['settings']
        labels=tuple(meta['phase_labels']); shape=f['prior'].shape; spacing=meta['output_spacing_zyx_mm']
        if meta['scan_id']!=case_id or meta['target_kind']!='source_ct_resampling_v1' or meta['intensity_domain']!='calibrated_mu':
            raise ValueError(f'{case_id}: unexpected original data identity/domain')
        n=len(p['angles_rad']); angles=p['angles_rad'][:]; view_labels=p['state_label'][:]
        if tuple(np.unique(view_labels))!=labels or n!=s['n_projections']:
            raise ValueError(f'{case_id}: mismatched actual phases in projections')
        projections=p['mixed_line_integral'][:]
        if not np.isfinite(projections).all():raise ValueError('Nonfinite raw projections')
        print(f'CACHE SOURCE {case_id} 600-view data loaded in {time.perf_counter()-started:.1f}s',flush=True)
        views=ViewTable(range(n),np.arange(n,dtype=float),angles,view_labels,
                        time_source='simulated_uniform_view_clock_nominal_not_measured_seconds')
        windows=select_windows(views,ShortScan.centered_cone(s['n_detector_cols']*s['d_detector_col_mm'],s['dsd_mm']),labels)
        if any(w.status!='ok' for w in windows):raise ValueError(f'{case_id}: incomplete short scan')
        estimate=count*np.prod(patch_shape)*(4*(1+27*len(labels))+len(labels))
        if shutil.disk_usage(output.parent).free<estimate+8*1024**3:
            raise RuntimeError(f'{case_id}: insufficient space for the bounded patch cache')
        origins=choose_regions(f['valid_mask'],patch_shape,count,seed,case_id,min_valid_fraction)
        print(f'CACHE CROPS {case_id} origins={origins} elapsed={time.perf_counter()-started:.1f}s',flush=True)
        full_grid=Grid.diagonal(shape,spacing,tuple(-(np.asarray(shape)-1)*np.asarray(spacing)/2))
        calibration=Calibration(tuple(meta['calibration']['coefficients']),True)
        radii=[s['n_detector_cols']*s['d_detector_col_mm']*s['dso_mm']/s['dsd_mm']/2-s['fov_mask_shrink_pixels']/2*d for d in spacing[1:]]
        grids,backends,dirs,report=[],[],[],[]
        for i,origin in enumerate(origins):
            region=tuple(slice(a,a+k) for a,k in zip(origin,patch_shape))
            grid=full_grid.subgrid(region)
            spec={'grid':asdict(grid),'detector_shape_vu':list(projections.shape[1:]),
                  'detector_spacing_vu_mm':[s['d_detector_row_mm'],s['d_detector_col_mm']],
                  'dso_mm':s['dso_mm'],'dsd_mm':s['dsd_mm'],
                  'padding_vu':[s['padding_row_pixels'],s['padding_col_pixels']],'fov_radius_yx_mm':radii}
            backend,_=TigreFDK.from_manifest(spec)
            directory=temp/f'patch_{i:02d}';directory.mkdir()
            np.save(directory/'sparse_fdk.npy',f['cbct'][(slice(None),*region)].astype(np.float32))
            np.save(directory/'target.npy',f['target'][(slice(None),*region)].astype(np.float32))
            np.save(directory/'roi.npy',f['valid_mask'][(slice(None),*region)].astype(bool))
            grids.append(grid);backends.append(backend);dirs.append(directory)
            report.append({'origin_zyx':origin,'region':region})
        weighted=backends[0].preprocess(projections,views.angles_rad,short=False)
        idx=np.arange(n)
        for i,(backend,directory,r) in enumerate(zip(backends,dirs,report)):
            raw=backend.backproject(weighted,idx)
            error=sum_error(f['prior'][r['region']],calibration(raw))
            if error.relative_l2>.01 and error.max_absolute>1e-5:
                raise RuntimeError(f'{case_id} patch {i}: FDK prior differs from original {error}')
            r['prior_error']=asdict(error)
            del r['region']
            np.save(directory/'full_fdk.npy',raw)
        print(f'CACHE PRIOR {case_id} matched original prior elapsed={time.perf_counter()-started:.1f}s',flush=True)
        for window in windows:
            indices=np.asarray(window.indices,dtype=int)
            short_weighted=backends[0].preprocess(projections[indices],views.angles_rad[indices],short=True)
            for i,(backend,directory) in enumerate(zip(backends,dirs)):
                full=np.stack([backend.backproject(weighted,group) for group in window.groups])
                short=np.stack([backend.backproject(short_weighted,np.asarray(group)-indices[0]) for group in window.groups])
                short_fdk=backend.backproject(short_weighted,np.arange(len(indices)))
                error=sum_error(short_fdk,short.sum(axis=0))
                if error.relative_l2>.001 and error.max_absolute>1e-5:
                    raise RuntimeError(f'{case_id} patch {i} phase {window.phase}: PAR additivity {error}')
                if not all(np.isfinite(a).all() for a in (full,short,short_fdk)):
                    raise ValueError(f'{case_id}: nonfinite FDK contributions')
                directory=directory/f'phase_{window.phase:02d}';directory.mkdir()
                np.save(directory/'short_fdk.npy',short_fdk)
                np.save(directory/'short_contributions.npy',short)
                np.save(directory/'full_contributions.npy',full)
                _json(directory/'metadata.json',{'window':asdict(window),'short_sum_error':asdict(error)})
                del full,short,short_fdk
            del short_weighted
            print(f'CACHE {case_id} phase={window.phase} patches={count} elapsed={time.perf_counter()-started:.1f}s',flush=True)
        for i,(grid,directory,r) in enumerate(zip(grids,dirs,report)):
            _json(directory/'cache.json',{'schema_version':1,'case_id':case_id,'animal_id':meta['biological_animal_id'],
                'phases':labels,'grid':asdict(grid),'calibration':asdict(calibration),'raw_intensity_domain':'raw_mu',
                'intensity_domain':'calibrated_mu','patch_index':i,**r,'recipe':recipe})
        bank={'recipe':recipe,'phases':labels,'patches':report,'seconds':time.perf_counter()-started}
        _json(temp/'bank.json',bank)
    temp.replace(output)
    print(f'CACHE DONE {case_id} patches={count} seconds={bank["seconds"]:.1f}',flush=True)
    return bank


class HeartScan:
    def __init__(self,row,projection,root,settings):
        self.row,self.projection,self.root,self.settings=row,projection,root,settings
        self._resident_patches={}
        self.metadata={'case_id':row['case_id'],'animal_id':row['biological_animal_id'],'intensity_domain':'calibrated_mu'}
        if _stat(row['paired_h5'])!=_stat(root/'cases'/row['case_id']/'paired.h5') or _stat(projection['path'])!=projection['stat']:
            raise ValueError('Invalid staged input identity')

    def samples(self,epoch,split,seed,count):
        case_id=self.metadata['case_id']
        bank_dir=self.root/'patch_cache'/case_id
        bank=build_bank(self.row['paired_h5'],self.projection['path'],bank_dir,
                        case_id=case_id,**self.settings)
        indices=random.Random(f'{seed}:{epoch}:{split}:{case_id}:crop').sample(range(len(bank['patches'])),count)
        for index in indices:
            if index not in self._resident_patches:
                path=bank_dir/f'patch_{index:02d}'
                self._resident_patches[index]=(CachedCase(path,cache_arrays=True),
                    np.load(path/'target.npy',allow_pickle=False),np.load(path/'roi.npy',allow_pickle=False))
            yield self._resident_patches[index]


def load_heart_dataset(root, parent, settings):
    root=Path(root)
    inventory=_read(root/'inventory.json'); projections=_read(root/'projection_manifest.json')
    original=_read(root/'scan_split.json')
    parent_snapshot=parent.provenance.get('data_snapshot',{})
    if parent_snapshot.get('split')!=original:
        raise ValueError('Frozen parent scan split differs from original RSTAR4D split')
    projs={p['case_id']:p for p in projections}
    cases={r['case_id']:r for r in inventory['cases']}
    if set(projs)!=set(cases) or set(cases)!={c for v in original.values() for c in v}:
        raise ValueError('Incomplete verified scan/projection dataset')
    parent_cases={r['case_id']:r['sha256'] for r in parent_snapshot.get('cases',[])}
    if set(parent_cases)!=set(cases) or any(parent_cases[cid]!=row['paired_sha256'] for cid,row in cases.items()):
        raise ValueError('Staged gt_direct pairs differ from the frozen parent data provenance')
    split={}; data={}
    for key,old in [('train','train'),('validation','val'),('test','test')]:
        data[key]=[];split[key]=[]
        for cid in original[old]:
            row,p=cases[cid],projs[cid]
            if row['split']!=old or p['split']!=old:
                raise ValueError('Staged scan belongs to incorrect split')
            case=HeartScan(row,p,root,settings)
            data[key].append((case,None,None))
            split[key].append({'case_id':cid,'animal_id':row['biological_animal_id'],'phase_labels':row['phase_labels'],
                               'paired_sha256':row['paired_sha256'],'paired_stat':_stat(row['paired_h5']),
                               'projection_stat':p['stat']})
    return split,data
