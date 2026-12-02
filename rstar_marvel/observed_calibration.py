"""Validation-only residual-strength selection, no test tuning."""
import math,statistics,itertools
import numpy as np

def residual_moments(parent,pred,target,valid,slab=16):
    if parent.shape!=pred.shape or parent.shape!=target.shape or parent.shape!=valid.shape or parent.ndim!=4:
        raise ValueError('Expected paired physical 4D arrays')
    a=b=c=0.;n=0
    for t in range(len(parent)):
        for z in range(0,parent.shape[1],slab):
            k=(t,slice(z,z+slab))
            m=valid[k].astype(bool,copy=False)
            if not m.any():continue
            p=parent[k][m].astype(np.float64);e=p-target[k][m].astype(np.float64);d=pred[k][m].astype(np.float64)-p
            a+=float(np.dot(e,e));b+=float(np.dot(e,d));c+=float(np.dot(d,d));n+=len(e)
    if not n:raise ValueError('Empty fixed ROI')
    return dict(a=a,b=b,c=c,n=n)

def psnr_at_scale(moment,scale):
    if not 0<=scale<=2:raise ValueError('Residual scale out of bounded range')
    mse=(moment['a']+2*scale*moment['b']+scale**2*moment['c'])/moment['n']
    return 10*math.log10(.05**2/max(mse,1e-30))

def choose_validation_scale(moments,candidates=(.5,.75,1.,1.25,1.5)):
    if not moments:raise ValueError('Need complete validation moments')
    base=statistics.mean(psnr_at_scale(m,0) for m in moments)
    rows=[dict(scale=float(s),psnr_db=statistics.mean(psnr_at_scale(m,s) for m in moments)) for s in candidates]
    best=max(rows,key=lambda r:(r['psnr_db'],-abs(r['scale']-1)))
    return dict(**best,baseline_psnr_db=base,gain_db=best['psnr_db']-base,candidates=rows)

def joint_residual_moments(parent,fine_pred,coarse_delta,target,valid,slab=16):
    """Per-scan physical SSE polynomial for two independently observed corrections."""
    if any(x.shape!=parent.shape for x in (fine_pred,coarse_delta,target,valid)) or parent.ndim!=4:
        raise ValueError('Expected paired physical 4D arrays')
    a=b=c=d=e=f=0.;n=0
    for t in range(len(parent)):
        for z in range(0,parent.shape[1],slab):
            k=(t,slice(z,z+slab));m=valid[k].astype(bool,copy=False)
            if not m.any():continue
            p=parent[k][m].astype(np.float64);r=p-target[k][m].astype(np.float64)
            x=fine_pred[k][m].astype(np.float64)-p;y=coarse_delta[k][m].astype(np.float64)
            a+=float(r@r);b+=float(r@x);c+=float(x@x);d+=float(r@y);e+=float(y@y);f+=float(x@y);n+=len(r)
    if not n:raise ValueError('Empty fixed ROI')
    return dict(a=a,b=b,c=c,d=d,e=e,f=f,n=n)

def joint_psnr_at_scale(m,fine_scale,coarse_scale):
    x,y=fine_scale,coarse_scale
    if not 0<=x<=2 or not 0<=y<=2:raise ValueError('Correction strength outside bounded range')
    mse=(m['a']+2*x*m['b']+x*x*m['c']+2*y*m['d']+y*y*m['e']+2*x*y*m['f'])/m['n']
    return 10*math.log10(.05**2/max(mse,1e-30))

def choose_joint_validation_scale(moments,candidates=(0,.25,.5,.75,1.,1.25,1.5,1.75,2.)):
    if not moments:raise ValueError('Need complete validation moments')
    base=statistics.mean(joint_psnr_at_scale(m,0,0) for m in moments)
    rows=[dict(fine_scale=float(x),coarse_scale=float(y),psnr_db=statistics.mean(joint_psnr_at_scale(m,x,y) for m in moments)) for x in candidates for y in candidates]
    best=max(rows,key=lambda r:(r['psnr_db'],-abs(r['fine_scale']-1)-abs(r['coarse_scale']-1)))
    return dict(**best,baseline_psnr_db=base,gain_db=best['psnr_db']-base,candidates=rows)

def choose_ensemble_coefficients(moments,step=.125):
    """Validation-only nonnegative residual combination with total scale <=2."""
    if not moments or step<=0:raise ValueError('Need ensemble validation moments')
    n=len(moments[0]['b'])
    if not 2<=n<=4:raise ValueError('Bounded grid supports two to four candidates')
    grid=np.arange(0,2+step/2,step,dtype=np.float64)
    w=np.asarray([x for x in itertools.product(grid,repeat=n) if 0<sum(x)<=2+1e-8],np.float64)
    gains=[];bases=[]
    for m in moments:
        b=np.asarray(m['b'],np.float64);c=np.asarray(m['c'],np.float64)
        if b.shape!=(n,) or c.shape!=(n,n) or m['n']<=0:raise ValueError('Invalid moments')
        mse=(m['a']+2*w@b+np.einsum('bi,ij,bj->b',w,c,w))/m['n']
        base=10*np.log10(.05**2/max(m['a']/m['n'],1e-30));bases.append(base);gains.append(10*np.log10(.05**2/np.maximum(mse,1e-30))-base)
    gain=np.stack(gains).mean(0);i=int(np.argmax(gain));coef=w[i];scale=float(coef.sum())
    return dict(coefficients=coef.tolist(),weights=(coef/scale).tolist(),residual_scale=scale,gain_db=float(gain[i]),baseline_psnr_db=float(np.mean(bases)),psnr_db=float(np.mean(bases)+gain[i]),candidates=len(w),per_scan_gain=[float(x[i]) for x in gains])

def multi_residual_moments(parent,corrections,target,valid,slab=16):
    """Full-volume fixed-ROI SSE covariance for independent additive corrections."""
    if parent.ndim!=4 or parent.shape!=target.shape or parent.shape!=valid.shape or not 2<=len(corrections)<=4 or any(x.shape!=parent.shape for x in corrections):raise ValueError('Invalid residual inputs')
    k=len(corrections);a=0.;b=np.zeros(k,np.float64);c=np.zeros((k,k),np.float64);n=0
    for t in range(len(parent)):
        for z in range(0,parent.shape[1],slab):
            ix=(t,slice(z,z+slab));mask=valid[ix].astype(bool,copy=False)
            if not mask.any():continue
            e=parent[ix][mask].astype(np.float64)-target[ix][mask].astype(np.float64)
            d=np.stack([x[ix][mask].astype(np.float64) for x in corrections]);a+=float(e@e);b+=d@e;c+=d@d.T;n+=len(e)
    if not n:raise ValueError('Empty fixed ROI')
    return dict(a=a,b=b.tolist(),c=c.tolist(),n=n)

def choose_multi_residual_scales(moments,candidates=(0,.25,.5,.75,1.,1.25,1.5,1.75,2.)):
    """Select separate bounded strengths from validation alone."""
    if not moments:raise ValueError('Need validation moments')
    k=len(moments[0]['b']);w=np.asarray(list(itertools.product(candidates,repeat=k)),np.float64)
    if not 2<=k<=4 or (w<0).any() or (w>2).any():raise ValueError('Invalid scale grid')
    gains=[];bases=[]
    for m in moments:
        b=np.asarray(m['b'],np.float64);c=np.asarray(m['c'],np.float64)
        if b.shape!=(k,) or c.shape!=(k,k) or m['n']<=0:raise ValueError('Invalid moments')
        mse=(m['a']+2*w@b+np.einsum('bi,ij,bj->b',w,c,w))/m['n'];base=10*np.log10(.05**2/max(m['a']/m['n'],1e-30))
        gains.append(10*np.log10(.05**2/np.maximum(mse,1e-30))-base);bases.append(base)
    gain=np.stack(gains).mean(0);i=int(np.argmax(gain))
    return dict(scales=w[i].tolist(),gain_db=float(gain[i]),baseline_psnr_db=float(np.mean(bases)),psnr_db=float(np.mean(bases)+gain[i]),per_scan_gain=[float(x[i]) for x in gains],candidates=len(w))


def choose_joint_candidate_weights(moments,fine_count,incumbent,step=.125):
    """Bounded validation-only search including an exact incumbent.

    Fine models contribute nonnegative additive residual coefficients with
    total <=1.5. The remaining one or two full-field residuals each have a
    bounded strength <=1.25. The incumbent is retained even when it lies off
    the grid, so a new candidate cannot win merely by rounding the baseline.
    """
    if not moments or not 1<=fine_count<=4 or step<=0:raise ValueError('Invalid joint candidate search')
    k=len(moments[0]['b']);extra=k-fine_count;inc=np.asarray(incumbent,np.float64)
    if extra not in (1,2) or inc.shape!=(k,) or (inc<0).any() or not 0<inc[:fine_count].sum()<=1.5+1e-8 or (inc[fine_count:]>1.25).any():raise ValueError('Invalid incumbent')
    grid=np.arange(0,1.5+step/2,step);coarse=np.arange(0,1.25+step/2,step)
    f=[v for v in itertools.product(grid,repeat=fine_count) if 0<sum(v)<=1.5+1e-8]
    w=np.asarray([(*v,*q) for v in f for q in itertools.product(coarse,repeat=extra)],np.float64)
    w=np.vstack((inc[None],w));gains=[];bases=[]
    for m in moments:
        b=np.asarray(m['b'],np.float64);c=np.asarray(m['c'],np.float64)
        if b.shape!=(k,) or c.shape!=(k,k) or m['n']<=0 or m['a']<=0:raise ValueError('Invalid joint moments')
        mse=(m['a']+2*w@b+np.einsum('bi,ij,bj->b',w,c,w))/m['n'];base=10*np.log10(.05**2/(m['a']/m['n']));bases.append(base);gains.append(10*np.log10(.05**2/np.maximum(mse,1e-30))-base)
    gain=np.stack(gains).mean(0);i=int(np.argmax(gain));coef=w[i];scale=float(coef[:fine_count].sum())
    return dict(coefficients=coef.tolist(),fine_weights=(coef[:fine_count]/scale).tolist(),fine_scale=scale,coarse_scales=coef[fine_count:].tolist(),gain_db=float(gain[i]),incumbent_gain_db=float(gain[0]),gain_over_incumbent_db=float(gain[i]-gain[0]),baseline_psnr_db=float(np.mean(bases)),psnr_db=float(np.mean(bases)+gain[i]),per_scan_gain=[float(x[i]) for x in gains],candidates=len(w))


def validate_final_repeat_selection(first,validation,record,first_sha256,validation_sha256):
    """Explicit one-time historical repeat; does not turn a reused test into a new holdout.

    The default evaluator still enforces its larger .20 dB screening margin.
    A separately frozen, disclosed final selection can qualify with an actual
    complete validation gain >=1 dB and >=.10 dB over the first locked model.
    """
    delta=validation.get('delta_psnr_db',float('nan'));previous=first.get('validation_gain',float('nan'))
    lock=validation.get('lock',{})
    if not (validation.get('scope')=='val' and validation.get('complete') is True and validation.get('scans')==6 and validation.get('phases')==61 and math.isfinite(delta) and math.isfinite(previous) and delta>=max(1.,previous+.10) and lock.get('repeat_design') is True and lock.get('first_selection_sha256')==first_sha256):
        raise ValueError('Final repeat requires materially improved complete validation')
    if not (record.get('schema')=='observed_final_historical_repeat_v1' and record.get('first_selection_sha256')==first_sha256 and record.get('validation_sha256')==validation_sha256 and record.get('validation_gain')==delta and record.get('lock')==lock and record.get('test_used_for_selection') is False and record.get('repeat_not_independent') is True and bool(record.get('selection_basis'))):
        raise ValueError('Invalid immutable final repeat selection')
