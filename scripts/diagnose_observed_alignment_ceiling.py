"""Label-only registration ceiling for observed phase fusion (no real PAR).

Never exports fields or motion weights, never trains a production model. Uses
fixed validation label images to answer whether even near-oracle registration
of the *observed frozen parent* could materially reduce reconstruction error.
"""
from pathlib import Path
import argparse,json,math,statistics,time
import torch
from torch.nn import functional as F
from rstar_marvel.observed_data import DATA_ROOT,ObservedBank,SCHEMA
from rstar_marvel.phase_data_v2 import gpu_sample,fixed_target_roi
from rstar_marvel.observed_calibration import choose_validation_scale

def grid_for(fields,spacing):
    *_,z,y,x=fields.shape;shape=(z,y,x)
    axes=[torch.arange(n,device=fields.device,dtype=torch.float32) for n in shape];base=torch.stack(torch.meshgrid(*axes,indexing='ij'),0)
    points=base[None]+fields/spacing[None,:,None,None,None]
    size=fields.new_tensor(shape)[None,:,None,None,None]
    grid=((points+.5)*2/size-1).movedim(1,-1).flip(-1)
    support=((points>=-1e-5)&(points<=size-1+1e-5)).all(1)
    overflow=(F.relu(-points)+F.relu(points-size+1))*spacing[None,:,None,None,None]
    return grid,support,overflow

def oracle_register(labels,ids,spacing,roi,steps,max_mm,*,return_control=False):
    t=len(labels);k=len(ids);shape=labels.shape[-3:]
    low=F.avg_pool3d(labels[:,None],2,stride=2,ceil_mode=True,count_include_pad=False)[:,0]
    ls=low.shape[-3:];ctrl=tuple(max(2,(n+3)//4) for n in ls)
    fixed=F.avg_pool3d(roi[:,None].float(),2,stride=2,ceil_mode=True,count_include_pad=False)[:,0]>.98
    src=low[None].expand(k,*low.shape).reshape(k*t,1,*ls);target=low[ids,None].expand(k,t,*ls).reshape(k*t,*ls)
    fixed=fixed[:,None].expand(k,t,*ls).reshape(k*t,*ls)
    ident=(torch.arange(t,device=labels.device)[None]!=torch.as_tensor(ids,device=labels.device)[:,None]).reshape(k*t,1,1,1,1)
    raw=torch.zeros(k*t,3,*ctrl,device=labels.device,requires_grad=True);opt=torch.optim.Adam([raw],lr=.075)
    before=after=0.
    for i in range(steps):
        opt.zero_grad(set_to_none=True);d=max_mm*torch.tanh(F.interpolate(raw,size=ls,mode='trilinear',align_corners=False))*ident
        grid,support,overflow=grid_for(d,spacing*2)
        warped=F.grid_sample(src,grid,mode='bilinear',padding_mode='border',align_corners=False)[:,0]
        rec=(warped-target).square()[fixed].mean()
        if i==0:before=float(rec.detach())
        smooth=sum(torch.diff(d,dim=j+2).square().mean()/(spacing[j]*2)**2 for j in range(3))/3
        loss=rec+1e-5*d.square().mean()+1e-4*smooth+.003*overflow.square().mean()
        loss.backward();opt.step();after=float(rec.detach())
    with torch.no_grad():
        field=max_mm*torch.tanh(F.interpolate(raw,size=shape,mode='trilinear',align_corners=False))*ident
        grid,support,_=grid_for(field,spacing)
    result=(grid,support,before,after,float(field.norm(dim=1).mean()),float(field.norm(dim=1).max()))
    if return_control:return (*result,raw.detach().reshape(k,t,3,*ctrl))
    return result

def add(m,e,d):
    m['a']+=float(e.square().sum());m['b']+=float((e*d).sum());m['c']+=float(d.square().sum());m['n']+=len(e)

def run(a):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(4);p=json.loads(a.provenance.read_text());split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    allrows=[];moms={name:[] for name in ('unaligned_mean','oracle_aligned_mean','oracle_aligned_neighbors')}
    for cid in split['val']:
        bank=ObservedBank(a.banks/f'{cid}.h5',p);rows={k:dict(case=cid,a=0.,b=0.,c=0.,n=0) for k in moms};diags=[]
        for origin in bank.fixed:
            s=gpu_sample(bank.resident(origin));parent=s['parent'];gt=s['target'];t=len(parent)
            ids0=list(range(t)) if a.all_phases else sorted(set((0,t//2,t-1)))
            for j in range(0,len(ids0),a.target_batch):
                ids=ids0[j:j+a.target_batch];k=len(ids);roi=torch.stack([fixed_target_roi(s,i) for i in ids]);
                if not roi.any():continue
                if a.registration_source=='label':reg,reg_roi=gt,roi
                else:
                    reg={'parent':parent,'sparse':s['sparse'],'blend':parent*.8+s['sparse']*.2}[a.registration_source]
                    # No target/valid label enters the observed registration.
                    reg_roi=torch.zeros_like(roi);reg_roi[(slice(None),*s['center'])]=True
                grid,sup,before,after,mean,maxd=oracle_register(reg,ids,s['spacing'],reg_roi,a.steps,a.max_mm);shape=parent.shape[-3:]
                with torch.no_grad():
                    source=parent[None].expand(k,*parent.shape).reshape(k*t,1,*shape)
                    wp=F.grid_sample(source,grid,mode='bilinear',padding_mode='border',align_corners=False)[:,0].reshape(k,t,*shape);sup=sup.reshape(k,t,*shape)
                    ref=parent[ids];e=(ref-gt[ids])[roi]*.02
                    wm=(wp*sup).sum(1)/sup.sum(1).clamp_min(1)
                    dist=(torch.arange(t,device=parent.device)[None]-torch.as_tensor(ids,device=parent.device)[:,None]).abs().float()
                    weights=torch.exp(-dist/1.5)[...,None,None,None]*sup
                    wn=(wp*weights).sum(1)/weights.sum(1).clamp_min(1e-6)
                    ds={'unaligned_mean':parent.mean(0).expand_as(ref)-ref,'oracle_aligned_mean':wm-ref,'oracle_aligned_neighbors':wn-ref}
                    for name,delta in ds.items():add(rows[name],e,delta[roi]*.02)
                    diags.append((before,after,mean,maxd,float(sup.all(1)[roi].float().mean())))
            bank._resident.pop(origin,None)
        for name in moms:moms[name].append(rows[name])
        r=dict(case=cid,registration_before=statistics.mean(x[0] for x in diags),registration_after=statistics.mean(x[1] for x in diags),mean_field_mm=statistics.mean(x[2] for x in diags),max_field_mm=max(x[3] for x in diags),support=statistics.mean(x[4] for x in diags),moments=rows)
        print('ORACLE OBSERVED',cid,{k:v for k,v in r.items() if k!='moments'},flush=True);allrows.append(r)
    scores={k:choose_validation_scale(v,candidates=(0,.15,.25,.4,.5,.65,.8,1.,1.25)) for k,v in moms.items()}
    result=dict(scope='label_only_registration_ceiling_diagnostic_no_PARS' if a.registration_source=='label' else 'observed_only_registration_diagnostic_no_PARS',schema=SCHEMA,registration_source=a.registration_source,all_phases=a.all_phases,steps=a.steps,max_displacement_mm=a.max_mm,scores=scores,rows=allrows)
    a.out.write_text(json.dumps(result,indent=2));print(scores,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=35);p.add_argument('--target-batch',type=int,default=3);p.add_argument('--max-mm',type=float,default=4.);p.add_argument('--all-phases',action='store_true');p.add_argument('--registration-source',choices=['label','parent','sparse','blend'],default='label');run(p.parse_args())
