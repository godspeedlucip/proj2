"""Stage-II paired GT sanity checks, fixed central slabs of two protocols."""
import json
import numpy as np
import tifffile as tf
from cases import HOME,BASE,DATA,LOCAL
from infer import backbone
from model import load_osc,DEFAULT_RSTAR,preprocess


def cases():
    for k in LOCAL['slabs_round1']:
        d=BASE/'outputs'
        p=d/'round1_contrast_recon'/k/'Heart_with_contrast_back'
        q=d/'round1_contrast_gt_direct'/k/'Heart_with_contrast_back'
        assert json.loads((p/'reconstruction_config.json').read_text(encoding='utf-8-sig'))['settings']==json.loads((q/'gt_config.json').read_text(encoding='utf-8-sig'))['settings']
        yield k,p,q,11
    d=DATA/'H版分相核验'
    s=LOCAL['slabs_round4']
    yield 'training_animal',d/'h_pair'/s,d/'gt_direct_no_h'/s,10


def run():
    path=DEFAULT_RSTAR/'RSTAR/githubcode/checkpoints/checkpoints_Tetris2.pth'
    model,norm,_,predict=backbone(path,DEFAULT_RSTAR,'cuda','official_v1')
    results={}
    for case,d,q,n in cases():
        f=tf.memmap(d/'prior_image.tif',mode='r')
        z=len(f)//2
        sl=slice(z-24,z+24)
        def read(parent,suffix):
            return np.stack([tf.memmap(parent/f'phase_{j:02d}_{suffix}.tif',mode='r')[sl] for j in range(1,n+1)])
        p=np.asarray(f[sl])
        y=read(d,'reconstruction')
        gt=read(q,'gt')[:,6:-6]
        mask=read(q,'gt_valid_mask')[:,6:-6].astype(bool)
        soft=mask&(gt>.016)&(gt<.032)
        valid=mask[1:]&mask[:-1]
        gt_diff=np.diff(gt,axis=0)[valid]
        rows=dict(n=n,central_z0=[z-18,z+18],valid_voxels=int(mask.sum()))
        for tag,weight in [('baseline',None),('osc','runs/prior_2000.pt'),
                           ('adapt','adapt/prior_1000.pt'),('control','control/prior_1000.pt')]:
            inp=p if not weight else preprocess(load_osc(HOME/weight,'cuda'),p)
            v=predict(model,y,inp,norm,mode='tiled',tile=(12,*p.shape[1:]),overlap=(6,0,0),
                      device='cuda',amp=True)[:,6:-6]
            err=v-gt
            rmse=lambda x:float(np.sqrt(np.mean(x*x,dtype=np.float64)))
            rows[tag]=dict(psnr=float(20*np.log10(.05/rmse(err[mask]))),soft_rmse=rmse(err[soft]),
                           mae=float(abs(err[mask]).mean()),phase_corr=float(np.corrcoef(np.diff(v,axis=0)[valid],gt_diff)[0,1]))
            print(case,tag,rows[tag],flush=True)
        results[case]=rows
        (HOME/'evaluation/slabs.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    run()
