"""Optional measured-ray consistency diagnostic, NOT source-phase PAR.

The projector uses the observed scanner grid and measured ECG gate assignment.
Since the reconstructed heart grid is truncated relative to the measured object,
a smooth angular residual nuisance term is removed before the normalized
matched adjoint. GT is read solely for fixed-ROI scoring. No correction or
weight is saved for training, and the test split is forbidden.
"""
import argparse,copy,json,time
from pathlib import Path
import h5py,numpy as np
from scipy.ndimage import gaussian_filter1d
from rstar_marvel.observed_data import DATA_ROOT,PARENT_ONLY_ROOT,ObservedScan
from rstar_marvel.observed_calibration import residual_moments,choose_validation_scale
from scripts.cache_observed_parent import _check_existing

def main(a):
    import tigre
    from rstar4d.simulation.reference import TigreTool
    p=json.loads(a.provenance.read_text());sp=json.loads((DATA_ROOT/'scan_split.json').read_text());cid=a.case or sp['val'][0]
    if cid not in sp['val']:raise ValueError('Validation-only projection consistency diagnostic')
    _check_existing(PARENT_ONLY_ROOT,cid,'val',p);scan=ObservedScan(cid,'val',PARENT_ONLY_ROOT);arrays=scan.full_arrays();parent=arrays['parent']*.02;gt=arrays['target'];valid=arrays['valid'];case=DATA_ROOT/'cases'/cid;st=time.monotonic()
    with h5py.File(case/'projections.h5','r') as f:
        angles=f['angles_rad'][:].astype(np.float32);gates=f['state_label'][:];raw=f['mixed_line_integral'][:].astype(np.float32,copy=False);meta=json.loads(f.attrs['geometry_json'])
    if tuple(meta['target_shape_zyx'])!=scan.shape or not np.allclose(meta['target_spacing_zyx_mm'],scan.spacing) or set(gates)!=set(scan.phases):raise ValueError('Acquisition geometry/gate mismatch')
    geo=TigreTool.build_tigre_geometry(scan.shape,scan.spacing,n_detector=meta['nDetector'],d_detector=meta['dDetector'],dso=meta['DSO'],dsd=meta['DSD']);geo.offOrigin=np.zeros(3,np.float32)
    # Only the measured rays assigned to each acquired ECG gate. No PAR images are formed.
    length=tigre.Ax(np.ones(scan.shape,np.float32),copy.deepcopy(geo),angles,projection_type='Siddon');length=np.asarray(length,np.float32);rayvalid=length>max(5.,.1*float(length.max()));print('RAY LENGTH',float(length.min()),float(length.max()),float(rayvalid.mean()),'seconds',time.monotonic()-st,flush=True)
    residual=np.empty_like(raw);groups=[]
    for i,phase in enumerate(scan.phases):
        idx=np.flatnonzero(gates==phase);groups.append(idx);pred=tigre.Ax(np.ascontiguousarray(parent[i]),copy.deepcopy(geo),angles[idx],projection_type='Siddon');residual[idx]=raw[idx]-pred
        print('FORWARD',i+1,len(scan.phases),'views',len(idx),'raw residual rms',float(np.sqrt(np.mean(residual[idx]**2))),'seconds',time.monotonic()-st,flush=True)
    del raw
    reports=[]
    for sigma in a.sigma:
        # Smooth angular nuisance models out-of-grid / slowly varying static rays.
        smooth=gaussian_filter1d(residual,sigma,axis=0,mode='nearest');hp=residual-smooth;del smooth
        update=np.empty_like(parent)
        for i,idx in enumerate(groups):
            mask=rayvalid[idx];normalized=np.divide(hp[idx],np.maximum(length[idx],1.),out=np.zeros_like(hp[idx]),where=mask)
            numerator=tigre.Atb(normalized.astype(np.float32),copy.deepcopy(geo),angles[idx],backprojection_type='matched')
            denominator=tigre.Atb(mask.astype(np.float32),copy.deepcopy(geo),angles[idx],backprojection_type='matched')
            update[i]=np.clip(np.divide(numerator,np.maximum(denominator,1e-8),out=np.zeros_like(numerator),where=denominator>1e-8),-.006,.006)
            print('ADJOINT',sigma,i+1,len(groups),'rms',float(np.sqrt(np.mean(update[i]**2))),'seconds',time.monotonic()-st,flush=True)
        del hp
        candidates={}
        for name,d in (('full_residual',update),('phase_varying_residual',update-update.mean(0))):
            pred=parent+d;m=residual_moments(parent,pred,gt,valid);r=choose_validation_scale([m],candidates=(0,.1,.25,.5,.75,1.,1.25,1.5,2.));candidates[name]=r
            print('SCORE',sigma,name,r['gain_db'],'scale',r['scale'],flush=True);del pred
        reports.append(dict(sigma_views=sigma,candidates=candidates));del update
    out=dict(scope='validation_only_measured_ray_consistency_not_source_phase_PAR',case=cid,phases=len(scan.phases),geometry='observed_truncated_scanner_grid',scores=reports,seconds=time.monotonic()-st)
    a.out.write_text(json.dumps(out,indent=2));print(out,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--case');p.add_argument('--sigma',type=float,nargs='+',default=[8.,16.]);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
