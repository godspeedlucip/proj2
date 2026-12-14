"""New-protocol sensitivity check using the archived 400-view scan and its fixed ROIs."""
from scipy.signal import fftconvolve
import numpy as np
import json
from cases import DATA,HOME,LOCAL
from model import load_osc,preprocess
from directions import mad


def score(vol,center,masks):
    pitch=.75
    y,x=np.indices(vol.shape[-2:])
    bins=np.rint((np.arctan2(y-center[0],x-center[1])%np.pi)/(np.pi/12)).astype(int)%12
    core=np.hypot(y-center[0],x-center[1])*pitch<3
    gy,gx=np.mgrid[-24:25,-24:25]*pitch
    rad,cross=np.zeros_like(vol),np.zeros_like(vol)
    for i in range(12):
        a=i*np.pi/12
        u=gx*np.cos(a)+gy*np.sin(a)
        v=gy*np.cos(a)-gx*np.sin(a)
        def kernel(w):
            k=np.exp(-.5*((u/6)**2+(v/w)**2))
            return k/k.sum()
        r=fftconvolve(vol,(kernel(.6)-kernel(2.)).astype('f4')[None],axes=(-2,-1),mode='same')
        for img,offset in [(rad,0),(cross,6)]:
            sel=bins==(i+offset)%12
            img[:,sel]=r[:,sel]
    return np.median([[mad(r[m]),mad(q[m]),np.median(v[core])-np.median(v[m])]
                      for v,r,q,m in zip(vol,rad,cross,masks)],axis=0)


def run():
    d=DATA/'伪影溯源与复现'
    with np.load(d/'external-eval.npz') as f:
        src={k:f[k] for k in ('strong','weak')}
        args=(f['center'],f['mask'])
    ref=json.loads((d/'external.json').read_text(encoding='utf-8-sig'))['stats']
    rows={}
    for k in ('strong','weak'):
        scan=LOCAL.get('external_scans',{}).get(k,k)
        p=src[k]
        raw=score(p,*args)
        np.testing.assert_allclose(raw,[ref[scan][a] for a in ('radial','tangential','lumen_wall_contrast')],rtol=.002)
        rows[k]={'raw':raw.tolist()}
        for name,path in [('sim','runs/prior_2000.pt'),('adapt','adapt/prior_1000.pt'),('control','control/prior_1000.pt')]:
            if not (HOME/path).exists(): continue
            m=load_osc(HOME/path,'cuda')
            q=preprocess(m,p)
            result=score(q,*args)
            rows[k][name]=dict(measure=result.tolist(),change_pct=(100*(result/raw-1)).tolist())
    print(rows)
    (HOME/'evaluation'/'external.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    run()
