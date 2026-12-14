"""Evaluate before/after paired RSTAR runs. All tissue masks are defined on baseline."""
from pathlib import Path
import argparse
import json
import csv
import numpy as np
import tifffile as tf
from cases import HOME,REAL
from directions import Z,directional,roi


def read(d):
    return [tf.memmap(f,mode='r') for f in sorted(d.glob('phase_*.tif'))]


def measure(d,methods):
    base=read(d/'baseline')
    variants=[read(d/m) for m in methods]
    assert len(base) in (10,11) and all(len(x)==len(base) for x in variants)
    rows=[]
    from scipy.ndimage import gaussian_filter
    for t,f in enumerate(base):
        for i,z in enumerate(Z):
            stack=np.stack([f[z]]+[v[t][z] for v in variants])
            scores,mask=directional(stack,i)
            g=gaussian_filter(stack,(0,1.2,1.2))
            grad=np.hypot(*np.gradient(g,axis=(1,2)))
            edge=(grad[0]>.0015)&(g[0]>.02)&(g[0]<.040)
            bright=stack[0]>=.040
            for j,m in enumerate(methods,1):
                delta=stack[j]-stack[0]
                rows.append(dict(phase=t+1,page=int(z+1),z=int(z),method=m,
                    radial0=scores[0,0],radial1=scores[j,0],
                    radial_pct=100*(scores[j,0]/scores[0,0]-1),
                    cross_pct=100*(scores[j,1]/scores[0,1]-1),
                    delta_mae=float(abs(delta[mask]).mean()),
                    bright_shift=float(np.mean(delta[bright])) if bright.any() else None,
                    bright_mae=float(np.mean(abs(delta[bright]))) if bright.any() else None,
                    edge_pct=float(100*(grad[j,edge].mean()/grad[0,edge].mean()-1)),
                    edge_abs_pct=float(100*abs(grad[j,edge]-grad[0,edge]).sum()/grad[0,edge].sum())))
    with (d/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out={}
    for tag,vs in zip(methods,variants):
        r=[a for a in rows if a['method']==tag]
        s={k:float(np.median([a[k] for a in r if a[k] is not None]))
           for k in ['radial_pct','cross_pct','delta_mae','bright_shift','bright_mae','edge_pct','edge_abs_pct']}
        s['pages']={int(z+1):float(np.median([a['radial_pct'] for a in r if a['z']==z])) for z in Z}
        s['radial_decreased']=int(sum(a['radial_pct']<0 for a in r))
        s['total']=len(r)
        s['bright_samples']=sum(a['bright_mae'] is not None for a in r)
        b=np.stack([f[Z] for f in base])
        y=np.stack([v[Z] for v in vs])
        a=b-b.mean(axis=0)
        v=y-y.mean(axis=0)
        s['temporal_std_pct']=float(100*(v.std()/a.std()-1))
        s['centered_correlation']=float((a*v).mean()/a.std()/v.std())
        out[tag]=s
    print(d.name,out,flush=True)
    (d/'metrics.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=HOME/'public_comparison')
    ap.add_argument('--methods',nargs='+',default=['osc'])
    args=ap.parse_args()
    for d in sorted(args.root.glob('cycle*')):
        measure(d,args.methods)
