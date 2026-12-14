"""Extra checks, kept separate from main inference. Reuse the public baseline."""
import argparse
import json
from pathlib import Path
import numpy as np
import tifffile as tf
from cases import HOME,REAL,TEST,pair,save
from model import load_osc,preprocess,DEFAULT_RSTAR
from infer import load_real,backbone
from directions import Z,summary,assess


def run(methods,root,abhc):
    path=DEFAULT_RSTAR/'RSTAR/githubcode/checkpoints/checkpoints_Tetris2.pth'
    m,norm,_,predict=backbone(path,DEFAULT_RSTAR,'cuda','official_v1')
    p=tf.imread(REAL/'prior.tif')
    stats={}
    for tag in methods:
        if tag=='abhc':
            q=tf.imread(abhc)
        else:
            osc=load_osc(HOME/tag/'prior_1000.pt','cuda')
            q=preprocess(osc,p)
            save(root/('prior_'+tag+'.tif'),q)
        stats[tag]=summary(assess(p[None,Z],{tag:(p-q)[Z]}))[tag]
        print(tag,stats[tag],flush=True)
        for key in ['cycle1','cycle2']:
            d=root/key
            if (d/tag).exists():
                raise FileExistsError(d/tag)
            info=json.loads((d/'config.json').read_text())
            assert info['public'] and info['normalization']==norm
            data,ref=load_real(key)
            assert np.array_equal(ref,p)
            v=predict(m,data,q,norm,mode='tiled',tile=info['tile'],overlap=info['overlap'],
                      device='cuda',amp=info['amp'])
            for i,x in enumerate(v):
                save(d/tag/f'phase_{i+1:02d}.tif',x)
            del data,v
            print(key,tag,flush=True)
        if tag!='abhc':
            # Fixed subset, unrelated to the real scan. Keep separate from full-volume results.
            for case in TEST:
                c,a=pair(case)
                c=c[::8]
                a=a[::8]
                clean=preprocess(osc,c+a)
                ctrl=preprocess(osc,c)
                rms=lambda x:float(np.sqrt(np.mean(x*x,dtype='f8')))
                stats[tag][case]=dict(gain_pct=100*(1-rms(clean-c)/rms(a)),control_rmse=rms(ctrl-c))
        (root/('check_'+tag+'.json')).write_text(json.dumps(stats[tag],indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('methods',nargs='+',choices=['adapt','control','abhc'])
    ap.add_argument('--root',type=Path,default=HOME/'public_comparison')
    ap.add_argument('--abhc',type=Path,default=HOME.parents[1]/'ref/streak_lab/results/prior/abhc.tif')
    args=ap.parse_args()
    run(args.methods,args.root,args.abhc)
