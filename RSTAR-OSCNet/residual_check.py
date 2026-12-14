"""Exploratory agreement with the pre-existing measured residual, never a GT."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter
import tifffile as tf
from cases import HOME,REAL
from directions import SEP,Z,roi


def bandpass(x):
    return gaussian_filter(x,(0,1.2,1.2))-gaussian_filter(x,(0,7.,7.))


def run():
    root=HOME/'public_comparison'
    p=tf.memmap(REAL/'prior.tif',mode='r')[Z]
    templ=bandpass(tf.memmap(next(SEP.glob('02*.tif')),mode='r')[Z])
    masks=[roi(p[i],i)[0] for i in range(len(Z))]
    def coeff(x):
        b=bandpass(x)
        return np.array([np.cov(a[m],r[m],ddof=0)[0,1]/np.var(r[m]) for a,r,m in zip(b,templ,masks)])
    def rows(d):
        return np.array([coeff(tf.memmap(f,mode='r')[Z]) for f in sorted(d.glob('phase_*.tif'))])
    out={'prior':float(np.median(coeff(p)))}
    for k in ['cycle1','cycle2']:
        d=root/k
        raw=rows(d/'baseline')
        series={'baseline':float(np.median(raw))}
        if k=='cycle1':
            h=rows(REAL/'phase_pred')
            series['H_E200']=dict(median=float(np.median(h)),page113=float(np.median(h[:,0])))
        for tag in ['osc','control','adapt','abhc']:
            s=rows(d/tag)
            series[tag]=dict(median=float(np.median(s)),paired_delta=float(np.median(s-raw)),
                             n_decrease=int((s<raw).sum()))
        out[k]=series
    print(out)
    (HOME/'evaluation/residual_check.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    run()
