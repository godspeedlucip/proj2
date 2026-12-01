"""Build train-only hard-region proposals from frozen-host block error moments.

The training case order, patch size and validation set need not change. A
curriculum can use one uniform draw and one error-weighted draw per scan;
source error maps are training labels, never inference inputs. The proposal
weights are bounded to avoid rare high-error crops monopolizing training.
"""
import argparse
from pathlib import Path
from statistics import fmean
import numpy as np
from rstar4d.utils.io import read_json,read_jsonl,sha256,atomic_json


def box_sums(values,window):
    v=np.asarray(values,dtype=np.float64);window=tuple(map(int,window))
    if v.ndim!=3 or len(window)!=3 or min(window)<1 or any(a<b for a,b in zip(v.shape,window)):raise ValueError('Invalid box geometry')
    q=np.pad(v,((1,0),(1,0),(1,0)),mode='constant').cumsum(0).cumsum(1).cumsum(2);a,b,c=window
    return q[a:,b:,c:]-q[:-a,b:,c:]-q[a:,:-b,c:]-q[a:,b:,:-c]+q[:-a,:-b,c:]+q[:-a,b:,:-c]+q[a:,:-b,:-c]-q[:-a,:-b,:-c]


def patch_candidates(count,bias,sse,shape,phases,block=(4,16,16),patch=(16,128,128),min_valid_fraction=.5):
    n=np.asarray(count,dtype=np.float64);b=np.asarray(bias,dtype=np.float64);s=np.asarray(sse,dtype=np.float64);shape=tuple(map(int,shape));block=tuple(map(int,block));patch=tuple(map(int,patch))
    if n.ndim!=3 or n.shape!=b.shape or n.shape!=s.shape or len(shape)!=3 or len(block)!=3 or len(patch)!=3 or min(block)<1 or min(patch)<1 or phases<1 or not 0<min_valid_fraction<=1 or any(p%k or p>x for p,k,x in zip(patch,block,shape)) or n.shape!=tuple((x+k-1)//k for x,k in zip(shape,block)):
        raise ValueError('Incompatible aligned patch/profile geometry')
    if not all(np.isfinite(x).all() for x in (n,b,s)) or (n<0).any() or (s<0).any() or (s+1e-8*np.maximum(1,s)<n*b*b).any():raise ValueError('Invalid training error moments')
    window=tuple(p//k for p,k in zip(patch,block));extent=tuple((x-p)//k+1 for x,p,k in zip(shape,patch,block));sl=tuple(slice(0,k) for k in extent)
    counts=box_sums(n,window)[sl];total=box_sums(s,window)[sl];shared=box_sums(n*b*b,window)[sl];valid=counts>=min_valid_fraction*phases*np.prod(patch)-1e-6
    origins=np.argwhere(valid).astype(np.int32)*np.asarray(block,dtype=np.int32)
    if not len(origins):raise ValueError('No valid aligned training patch')
    return origins,np.maximum(total[valid],0)/counts[valid],np.maximum(shared[valid],0)/counts[valid]


def hard_probabilities(mse):
    v=np.asarray(mse,dtype=np.float64)
    if v.ndim!=1 or not len(v) or (v<0).any() or not np.isfinite(v).all():raise ValueError('Invalid patch error scores')
    if np.ptp(v)<1e-12:return np.full(len(v),1./len(v))
    median=max(float(np.median(v)),1e-7);weights=np.clip(v/median,.5,4.)**2
    return weights/weights.sum()


def build_schedule(root,out,manifest,split,host_hash,require=8):
    data={r['case_id']:r for r in read_jsonl(manifest)};sp=read_json(split);train={r['case_id'] for r in data.values() if str(r['animal_id']) in sp['train']};mh=sha256(manifest);seen=set();result=[]
    out.mkdir(parents=True,exist_ok=True)
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not (folder/'protocol.json').is_file():continue
        protocol=read_json(folder/'protocol.json');block=protocol.get('coarse_block_zyx')
        if protocol['split']!='train' or not block:continue
        if protocol['checkpoint_sha256']!=host_hash or protocol['manifest_sha256']!=mh or protocol['tile_zyx']!=[16,128,128] or protocol['overlap_zyx']!=[8,64,64] or protocol['normalization']!={'scale':.02,'offset':0.}:raise ValueError('Hard region source protocol mismatch')
        for p in sorted((folder/'cases').glob('*.json')):
            a=read_json(p);cid=a['case_id']
            if cid not in train or cid not in protocol['case_ids'] or cid in seen or a['split']!='train' or a['source_sha256']!=data[cid]['sha256'] or a['checkpoint_sha256']!=host_hash:raise ValueError('Nontraining or stale hard-region artifact')
            f=folder/a['coarse_profile'];digest=sha256(f)
            if digest!=a['coarse_sha256']:raise ValueError('Changed coarse profile')
            with np.load(f,allow_pickle=False) as d:
                names=d['feature_names'].tolist();phases=int(round(float(d['features'][0,0,0,names.index('phase_count')])*10));shape=d['shape_zyx'].tolist()
                if d['block_zyx'].tolist()!=block:raise ValueError('Coarse block size mismatch')
                origins,mse,common=patch_candidates(d['valid_counts'],d['bias'],d['sse'],shape,phases,block)
            prob=hard_probabilities(mse);path=out/f'{cid}.npz'
            if path.exists():raise FileExistsError('Use a new immutable schedule output directory')
            np.savez_compressed(path,origins=origins,probabilities=prob,patch_zyx=np.asarray((16,128,128)),shape_zyx=np.asarray(shape),source_sha256=np.asarray(data[cid]['sha256']))
            result.append({'case_id':cid,'source_sha256':data[cid]['sha256'],'npz':path.name,'sha256':sha256(path),'coarse_sha256':digest,'proposals':len(mse),
                           'uniform_mse':float(mse.mean()),'hard_mse':float(prob@mse),'uniform_common_mse':float(common.mean()),'hard_common_mse':float(prob@common)});seen.add(cid)
    if len(result)<require:raise ValueError('Insufficient complete training maps')
    summary={'scope':'train-only fixed-host hard-region sampling proposal, not achieved metric','host_sha256':host_hash,'manifest_sha256':mh,'split_sha256':sha256(split),
             'patch_zyx':[16,128,128],'min_valid_fraction':.5,'cases':result,'covered_train_cases':len(result),'total_train_cases':len(train),
             'uniform_mse_scan_equal':fmean(r['uniform_mse'] for r in result),'hard_mse_scan_equal':fmean(r['hard_mse'] for r in result),
             'uniform_common_mse_scan_equal':fmean(r['uniform_common_mse'] for r in result),'hard_common_mse_scan_equal':fmean(r['hard_common_mse'] for r in result)}
    atomic_json(out/'schedule.json',summary);return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--profiles',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--host-sha256',required=True)
    p.add_argument('--manifest',type=Path,default=Path('/data2/liuyang/proj_2/rstar-stam-pida/data/manifest.jsonl'));p.add_argument('--split',type=Path,default=Path('/data2/liuyang/proj_2/rstar-stam-pida/data/scan_split.json'));p.add_argument('--require',type=int,default=8);a=p.parse_args()
    s=build_schedule(a.profiles,a.out,a.manifest,a.split,a.host_sha256,a.require);print({k:v for k,v in s.items() if k!='cases'},flush=True)
