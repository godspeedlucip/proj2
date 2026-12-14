"""Read-only directional diagnostics. All masks are fixed on the baseline."""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from cases import DATA,PITCH
SEP=DATA/'实测造影条纹分离'

POINTS=np.load(SEP/'measured_geometry.npz')['points']
Z=POINTS[:,0].astype(int)


def filters():
    y,x=np.mgrid[-40:41,-40:41]*PITCH
    kernels=[]
    for a in np.arange(12)*np.pi/12:
        u=x*np.cos(a)+y*np.sin(a)
        v=y*np.cos(a)-x*np.sin(a)
        def gauss(w):
            k=np.exp(-.5*((u/6)**2+(v/w)**2))
            return k/k.sum()
        kernels.append((gauss(.6)-gauss(2.)).astype(np.float32))
    return kernels


KERNELS=filters()


def mad(x):
    return float(1.4826*np.median(abs(x-np.median(x))))


def roi(orig,i):
    _,cy,cx=POINTS[i]
    y,x=np.indices(orig.shape)
    angle=np.rint(np.arctan2(y-cy,x-cx)/(np.pi/12)).astype(int)%12
    radius=np.hypot(y-cy,x-cx)*PITCH
    sm=ndi.gaussian_filter(orig,1.5/PITCH)
    grad=np.hypot(*np.gradient(sm))
    mask=(radius>=18)&(radius<=38)&(sm>=.012)&(sm<=.038)
    mask &= grad<np.quantile(grad[mask],.75)
    return mask,angle


def directional(stack,i):
    # stack[0] is baseline, same ROI for all corrections.
    mask,theta=roi(stack[0],i)
    r=np.zeros_like(stack)
    q=np.zeros_like(stack)
    for j,k in enumerate(KERNELS):
        resp=fftconvolve(stack,k[None],mode='same',axes=(-2,-1))
        sel=theta==j
        r[:,sel]=resp[:,sel]
        sel=theta==((j+6)%12)
        q[:,sel]=resp[:,sel]
    values=np.array([[mad(x[mask]),mad(y[mask])] for x,y in zip(r,q)])
    return values,mask


def assess(frames,deltas):
    """frames: [T,9,Y,X]. deltas maps name to signed correction [9,Y,X]."""
    records=[]
    for t,f in enumerate(frames):
        for i,z in enumerate(Z):
            stack=np.stack([f[i]]+[f[i]-a[i] for a in deltas.values()])
            v,mask=directional(stack,i)
            g=ndi.gaussian_filter(stack,(0,1.2,1.2))
            strength=np.hypot(*np.gradient(g,axis=(1,2)))
            edge=(strength[0]>.0015)&(g[0]>.020)&(g[0]<.040)
            for j,method in enumerate(deltas,1):
                d=stack[0]-stack[j]
                bright=stack[0]>=.040
                records.append(dict(method=method,phase=t+1,page=int(z+1),z=int(z),
                      n=int(mask.sum()),radial=v[0,0],cross=v[0,1],
                      radial_pct=100*(v[j,0]/v[0,0]-1),cross_pct=100*(v[j,1]/v[0,1]-1),
                      soft_mae=float(abs(d[mask]).mean()),mean_shift=float(d[mask].mean()),
                      edge_change_pct=float(100*(strength[j,edge].mean()/strength[0,edge].mean()-1)),
                      edge_abs_change_pct=float(100*abs(strength[j,edge]-strength[0,edge]).sum()/strength[0,edge].sum()),
                      bright_max=float(abs(d[bright]).max(initial=0))))
    return records


def summary(rows):
    out={}
    for k in sorted(set(a['method'] for a in rows)):
        r=[a for a in rows if a['method']==k]
        out[k]={j:float(np.median([a[j] for a in r])) for j in
                ['radial_pct','cross_pct','soft_mae','edge_change_pct','edge_abs_change_pct']}
        out[k]['bright_max']=max(a['bright_max'] for a in r)
        out[k]['radial_decreased']=int(sum(a['radial_pct']<0 for a in r))
        out[k]['n']=len(r)
        out[k]['pages']={int(z+1):float(np.median([a['radial_pct'] for a in r if a['z']==z])) for z in Z}
    return out
