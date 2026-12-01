"""Compact coarse 3D full-scan bias features and exact block error moments."""
import os
from pathlib import Path
import tempfile
import numpy as np


def _geometry(shape,block):
    if len(shape)!=3 or len(block)!=3 or any(k<1 for k in block):raise ValueError('Invalid coarse grid')
    return tuple((n+k-1)//k for n,k in zip(shape,block))


def _slab(v,zlo,block,grid,mode):
    bz,by,bx=block;_,_,y,x=v.shape;part=np.asarray(v[:,zlo:zlo+bz]);pads=((0,0),(0,bz-part.shape[1]),(0,grid[1]*by-y),(0,grid[2]*bx-x))
    return np.pad(part,pads,mode=mode) if any(p[1] for p in pads) else part


def _view(v,block,grid):
    bz,by,bx=block;return v.reshape(v.shape[0],bz,grid[1],by,grid[2],bx)


def coarse_observable_features(pred,cbct,prior,scale,block=(4,16,16)):
    if pred.ndim!=4 or cbct.shape!=pred.shape or prior.shape!=pred.shape[1:] or scale<=0:raise ValueError('Invalid observable volume')
    t,z,y,x=pred.shape;grid=_geometry((z,y,x),block);bz,by,bx=block;result=[]
    names=['relative_z','relative_y','relative_x','axial_edge_distance','y_edge_distance','x_edge_distance','phase_count','axial_length','height','width']
    basic=('mean','std','abs_mean','negative_fraction','above_peak_fraction')
    for name in ('host','fdk','prior'):names.extend(f'{name}_{s}' for s in basic)
    names+=['host_temporal_std','fdk_temporal_std','host_phase_mean_std','fdk_phase_mean_std',
            'host_minus_prior','fdk_minus_prior','host_minus_fdk','host_prior_corr','fdk_prior_corr']
    yy=np.minimum((np.arange(grid[1])+.5)*by,y-.5)/y;xx=np.minimum((np.arange(grid[2])+.5)*bx,x-.5)/x;Y,X=np.meshgrid(yy,xx,indexing='ij')
    reduce=(0,1,3,5)
    def mean(v):return v.mean(axis=reduce,dtype=np.float64)
    def describe(v):
        m=mean(v);std=np.sqrt(np.maximum(mean(v*v)-m*m,0));return [m,std,mean(np.abs(v)),mean(v<0),mean(v>2.5)]
    def temporal(v):
        return [mean(v.std(axis=0,keepdims=True)),v.mean(axis=(1,3,5),dtype=np.float64).std(axis=0)]
    for i in range(grid[0]):
        p=_view(_slab(pred,i*bz,block,grid,'edge').astype(np.float32)/scale,block,grid);f=_view(_slab(cbct,i*bz,block,grid,'edge').astype(np.float32)/scale,block,grid)
        r=_view(_slab(prior[None],i*bz,block,grid,'edge').astype(np.float32)/scale,block,grid);a,b,c=describe(p),describe(f),describe(r)
        Z=np.full_like(Y,min((i+.5)*bz,z-.5)/z);coords=[Z,Y,X,np.minimum(Z,1-Z),np.minimum(Y,1-Y),np.minimum(X,1-X),np.full_like(Y,t/10.),np.full_like(Y,z/600.),np.full_like(Y,y/256.),np.full_like(Y,x/256.)]
        pt=temporal(p);ft=temporal(f)
        corrp=(mean(p*r)-a[0]*c[0])/np.maximum(a[1]*c[1],1e-8);corrf=(mean(f*r)-b[0]*c[0])/np.maximum(b[1]*c[1],1e-8)
        fields=coords+a+b+c+[pt[0],ft[0],pt[1],ft[1],a[0]-c[0],b[0]-c[0],a[0]-b[0],np.clip(corrp,-1,1),np.clip(corrf,-1,1)]
        result.append(np.stack(fields,axis=-1).astype(np.float32))
    features=np.stack(result)
    if features.shape!=(*grid,len(names)) or not np.isfinite(features).all():raise FloatingPointError('Invalid coarse observable features')
    return names,features


def coarse_error_moments(pred,target,valid,scale,block=(4,16,16)):
    if pred.ndim!=4 or pred.shape!=target.shape or valid.shape!=pred.shape or scale<=0:raise ValueError('Invalid coarse labels')
    grid=_geometry(pred.shape[1:],block);bz=block[0];counts=[];bias=[];sse=[];reduce=(0,1,3,5)
    for i in range(grid[0]):
        p=_view(_slab(pred,i*bz,block,grid,'constant'),block,grid).astype(np.float64);g=_view(_slab(target,i*bz,block,grid,'constant'),block,grid).astype(np.float64)
        m=_view(_slab(valid,i*bz,block,grid,'constant'),block,grid).astype(bool);err=(p-g)/scale;count=m.sum(axis=reduce,dtype=np.int64);total=(err*m).sum(axis=reduce);sq=(err*err*m).sum(axis=reduce)
        counts.append(count);bias.append(total/np.maximum(count,1));sse.append(sq)
    return np.stack(counts),np.stack(bias),np.stack(sse)


def save_coarse_profile(path,pred,cbct,prior,target,valid,scale,block=(4,16,16)):
    names,features=coarse_observable_features(pred,cbct,prior,scale,block);counts,bias,sse=coarse_error_moments(pred,target,valid,scale,block)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.stem+'.',suffix='.npz',dir=path.parent);os.close(fd)
    try:
        np.savez_compressed(tmp,feature_names=np.asarray(names),features=features,valid_counts=counts,bias=bias,sse=sse,block_zyx=np.asarray(block),shape_zyx=np.asarray(pred.shape[1:]));os.replace(tmp,path)
    except BaseException:
        if os.path.exists(tmp):os.unlink(tmp)
        raise
    return counts,bias,sse
