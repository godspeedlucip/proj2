"""Train the complete OSCNet, without metal-removal weights or real targets."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from cases import HOME,TRAIN,pair,DATA
from model import make_osc,prior_forward,SCALE,OPTIONS,load_osc


def sample(data,b,mix,n=64):
    dev=data.device
    def rand(*dims):
        return torch.rand(b,*dims,device=dev)
    def patch():
        i=(rand()*len(data)).long()
        z=(48+rand()*184).long()
        d=data[i,:,z]
        xy=torch.arange(n,device=dev)-(n-1)*.5
        y,x=torch.meshgrid(xy,xy,indexing='ij')
        theta=torch.where(rand(1,1)<.5,torch.floor(rand(1,1)*4)*1.570796327,rand(1,1)*6.2831853)
        s,t=theta.sin(),theta.cos()
        u=x*t+y*s+torch.floor(48+rand(1,1)*192)+.5
        v=y*t-x*s+torch.floor(48+rand(1,1)*192)+.5
        return F.grid_sample(d,torch.stack([u,v],-1)*(2/287)-1,align_corners=True)
    c,a=patch().split(1,dim=1)
    if mix:
        a=patch()[:,1:2]*torch.sign(rand(1,1,1)-.5)
    a=a*(.5+rand(1,1,1))*(rand(1,1,1)>.2)
    return c+a,c


def loss_osc(x0,xs,arts,gt,art):
    # Original OSCNet train.py terms. The all-valid mask is implicit.
    image=torch.stack([x0,*xs])
    residue=torch.stack(arts)
    error=image-gt[None]
    d=residue-art[None]
    mse=error.square().mean((1,2,3,4))
    l1=error.abs().sum((1,2,3,4))
    la=d.abs().sum((1,2,3,4))
    return (.1*mse[:-1].sum()+mse[-1]+5.e-4*(.1*l1[:-1].sum()+l1[-1]+.1*la.sum()+la[-1]))


def train(args):
    if not TRAIN:
        raise ValueError(f'No training cases. Add one subdirectory per case under {DATA / "train"}.')
    start=time.time()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.allow_tf32=True
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    data=torch.stack([torch.from_numpy(np.stack(pair(k))).to(args.device) for k in TRAIN])
    m=make_osc().to(args.device).train() if not args.init else load_osc(args.init,args.device).train()
    style=None
    if args.style:
        import tifffile as tf
        # Isolated experiment only. This scan then becomes adaptation data.
        art=tf.imread(next((DATA/'实测造影条纹分离').glob('02*.tif')))
        style=torch.from_numpy(art).to(args.device)
    opt=torch.optim.Adam(m.parameters(),lr=.00008 if args.init else .0002)
    schedule=torch.optim.lr_scheduler.MultiStepLR(opt,[int(.65*args.steps),int(.9*args.steps)],gamma=.4)
    records=dict(animals=TRAIN,seed=args.seed,batch=args.batch,n_params=sum(p.numel() for p in m.parameters()),
                 target_steps=args.steps,trace=[],style=args.style,init=args.init.name if args.init else None)
    print(records,flush=True)
    for j in range(1,args.steps+1):
        p,c=sample(data,args.batch,mix=(j%2==0))
        if style is not None and j%2==0:
            # Use random measured streak patches on unrelated simulated anatomy.
            # Keep every odd batch, including simulated zero-streak controls.
            z=torch.randint(112,231,(args.batch,),device=args.device)
            yy=torch.randint(31,129,(args.batch,1,1),device=args.device)
            xx=torch.randint(62,161,(args.batch,1,1),device=args.device)
            t=torch.arange(64,device=args.device)
            patch=style[z[:,None,None],yy+t[:,None],xx+t[None,:]]
            patch=torch.rot90(patch,(j//2)%4,(-1,-2))
            p=c+patch[:,None]
        x0,xs,arts=prior_forward(m,p)
        loss=loss_osc(x0,xs,arts,c*SCALE,(p-c)*SCALE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if j%100==0 or j in (1,10,args.steps):
            stat=dict(step=j,loss=round(float(loss),5),elapsed=round(time.time()-start,1))
            if not np.isfinite(stat['loss']): raise FloatingPointError(stat)
            print(stat,flush=True)
            records['trace'].append(stat)
            (out/'trace.json').write_text(json.dumps(records,indent=2))
        if j%500==0 or j==args.steps:
            bundle=dict(state_dict=m.state_dict(),step=j,options=OPTIONS,scale=SCALE,animals=TRAIN,style=args.style)
            torch.save(bundle,out/f'prior_{j}.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda')
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--seed',type=int,default=63)
    p.add_argument('--style',action='store_true')
    p.add_argument('--init',type=Path)
    p.add_argument('--out',type=Path,default=HOME/'runs')
    train(p.parse_args())
