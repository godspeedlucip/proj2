"""Score the two native readouts against signed labels. No real data fitting."""
import argparse
import json
import numpy as np
import tifffile as tf
from cases import TEST,HOME,REAL,DATA,pair,save
from model import load_osc,preprocess
from directions import Z,assess,summary


def rms(x):
    return float(np.sqrt(np.mean(x*x,dtype='f8')))


def evaluate(ck,device,out):
    out.mkdir(exist_ok=True,parents=True)
    model=load_osc(ck,device)
    result={}
    for name in [*TEST,'cycle1']:
        if name=='cycle1':
            p=tf.imread(REAL/'prior.tif')
        else:
            c,a=pair(name)
            p=c+a
            soft=(c>=.016)&(c<.032)
        d,x=preprocess(model,p,return_x=True)
        if name=='cycle1':
            save(out/'prior_x.tif',x)
            save(out/'prior_minus_a.tif',d)
            r=summary(assess(p[None,Z],{'minus_a':(p-d)[Z],'x':(p-x)[Z]}))
            for tag,img in [('minus_a',d),('x',x)]:
                delta=img-p
                r[tag].update(bright_mae=float(abs(delta[p>=.040]).mean()),
                              bright_shift=float(delta[p>=.040].mean()),
                              bright_p99=float(np.quantile(abs(delta[p>=.040]),.99)),
                              max_delta=float(abs(delta).max()),outside_mae=float(abs(delta[p==0]).mean()))
        else:
            # Negative control on an evenly spaced subset of 32 uncorrupted planes.
            neg=c[::8]
            dc,xc=preprocess(model,neg,return_x=True)
            r={'baseline':{'rmse':rms(a),'soft':rms(a[soft])}}
            for tag,img,ctrl in [('minus_a',d,dc),('x',x,xc)]:
                err=img-c
                r[tag]=dict(rmse=rms(err),soft=rms(err[soft]),
                    gain_pct=100*(1-rms(err)/rms(a)),
                    soft_gain_pct=100*(1-rms(err[soft])/rms(a[soft])),
                    neg_rmse=rms(ctrl-neg),neg_bright_mae=float(abs(ctrl-neg)[neg>=.04].mean()),
                    bright_shift=float((img-p)[p>=.04].mean()),
                    bright_gt_rmse=rms(err[c>=.04]),bright_raw_rmse=rms(a[c>=.04]))
        result[name]=r
        print(name,r,flush=True)
        (out/'prior_metrics.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--osc',type=str,default=HOME/'runs/prior_2000.pt')
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--out',type=type(HOME),default=HOME/'evaluation')
    args=ap.parse_args()
    evaluate(args.osc,args.device,args.out)
