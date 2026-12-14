"""End-to-end fine-tuning on paired H volumes. Uses the project's existing networks and losses."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile as tf
import torch
from torch import nn

from cases import HOME
from infer import backbone
from model import DEFAULT_RSTAR, OPTIONS, SCALE, RSTARWithOSC, load_osc
from train_prior import loss_osc


class PairedVolume:
    def __init__(self, source, target):
        self.source, self.target = Path(source), Path(target)
        def read(path):
            return tf.memmap(path, mode='r')
        self.p, self.clean, self.grain, self.art = [
            read(self.source / (name + '.tif')) for name in
            ('prior_image', 'prior_image_clean', 'prior_noise_grain', 'prior_noise_streak')]
        keys = sorted(f.name[:-len('_reconstruction.tif')]
                      for f in self.source.glob('phase_*_reconstruction.tif'))
        if len(keys) < 2 or keys != [f'phase_{i+1:02d}' for i in range(len(keys))]:
            raise ValueError('Expected consecutive phase numbers from phase_01')
        self.phase = [read(self.source / (k + '_reconstruction.tif')) for k in keys]
        self.gt = [read(self.target / (k + '_gt.tif')) for k in keys]
        self.valid = [read(self.target / (k + '_gt_valid_mask.tif')) for k in keys]
        fields = [self.clean, self.grain, self.art, *self.phase, *self.gt, *self.valid]
        if self.p.ndim != 3 or any(x.shape != self.p.shape for x in fields):
            raise ValueError('Inconsistent grids. Supply registered ZYX arrays.')

    def sample(self, rng, patch, device, norm):
        if any(s < n for s, n in zip(self.p.shape, patch)):
            raise ValueError('Volume smaller than requested patch')
        for _ in range(30):
            start = [int(rng.integers(0, s-n+1)) for s,n in zip(self.p.shape, patch)]
            region = tuple(slice(a,a+n) for a,n in zip(start, patch))
            mask = np.stack([x[region] for x in self.valid]).astype(bool)
            if mask.mean() >= .85:
                break
        else:
            raise ValueError('Failed to find a patch with >=85% valid GT')
        p = self.p[region]
        c = self.clean[region] + self.grain[region]
        a = self.art[region]
        if not np.allclose(p, c+a, rtol=0, atol=2e-8):
            raise ValueError('Prior decomposition mismatch')
        def tensor(x):
            return torch.tensor(x, device=device, dtype=torch.float32)
        def normalize(x):
            return (tensor(x)+norm['offset'])/norm['scale']
        phase = normalize(np.stack([x[region] for x in self.phase]))
        inputs = torch.stack((phase, normalize(p).expand_as(phase)))[None]
        gt = normalize(np.stack([x[region] for x in self.gt]))[None,None]
        return (inputs, gt, torch.as_tensor(mask,device=device)[None,None],
                tensor(c)[:,None]*SCALE, tensor(a)[:,None]*SCALE, start)


def joint_losses(net, batch, compute_loss):
    x,gt,mask,clean,art,_ = batch
    # Observe the existing OSC output, preserving the graph for both losses.
    # The hook is scoped to one forward, including on failure.
    outputs = []
    hook = net.osc.register_forward_hook(lambda m, inputs, out: outputs.append(out))
    try:
        pred = net(x)
    finally:
        hook.remove()
    recon = compute_loss(pred,gt,mask,2,dict(kind='public_code',ssim_weight=.1))['total']
    x0,xs,arts = outputs[0]
    # Match the reflect padding in model.clean_prior. No supervision on the halo.
    def crop(v):
        return v[:,:,16:-16,16:-16]
    aux = loss_osc(crop(x0),[crop(v) for v in xs],[crop(v) for v in arts],clean,art)
    return recon,aux


def parameters(m):
    return torch.nn.utils.parameters_to_vector([v.detach() for v in m.parameters()])


def train(args):
    if args.steps < 1 or min(args.lr_rstar, args.lr_osc) <= 0 or args.aux_weight < 0:
        raise ValueError('Invalid step count, learning rate or auxiliary weight')
    if args.depth < 2 or args.depth%2 or args.side <= 16 or args.side%8:
        raise ValueError('Use even depth and a side multiple of 8 greater than 16')
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError('Choose a new output directory')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    ck = args.checkpoint
    if args.public:
        ck = args.source/'RSTAR/githubcode/checkpoints/checkpoints_Tetris2.pth'
        args.raw_profile = 'official_v1'
    r,norm,profile,_ = backbone(ck,args.source,args.device,args.raw_profile)
    from rstar4d.training.losses import compute_loss
    o = load_osc(args.osc,args.device)
    net = RSTARWithOSC(r,o,norm).train()
    # Keep pretraining statistics during small, strongly correlated slice batches.
    # BN affine weights remain trainable. Do not put Fconv_PCA into eval mode.
    for m in o.modules():
        if isinstance(m,nn.BatchNorm2d):
            m.eval()
    optimizer = torch.optim.Adam([dict(params=r.parameters(),lr=args.lr_rstar),
                                  dict(params=o.parameters(),lr=args.lr_osc)])
    volumes = [PairedVolume(*v) for v in args.pair]
    patch = (args.depth,args.side,args.side)
    args.out.mkdir(parents=True,exist_ok=True)
    snapshot = [parameters(m) for m in (r,o)]
    fc0 = o.fcnn.weights.detach().clone()
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    info = dict(steps=args.steps, seed=args.seed, device=args.device, patch=patch,
                public=args.public, backbone=ck.name, rstar_sha256=sha(ck), osc_sha256=sha(args.osc),
                profile=profile, normalization=norm, lr_rstar=args.lr_rstar, lr_osc=args.lr_osc,
                aux_weight=args.aux_weight, batch_norm='fixed moments, trainable affine',
                data=[dict(source=str(v.source),target=str(v.target),phases=len(v.phase)) for v in volumes],
                log=[])
    if args.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(args.device)
    for step in range(args.steps):
        idx = step % len(volumes)
        batch = volumes[idx].sample(rng,patch,args.device,norm)
        optimizer.zero_grad(set_to_none=True)
        recon,aux = joint_losses(net,batch,compute_loss)
        total = recon+args.aux_weight*aux
        if not torch.isfinite(total):
            raise FloatingPointError('Non-finite loss')
        if step==0:
            # Independent of the direct OSC loss, test the actual reconstruction path.
            gradient, = torch.autograd.grad(recon,o.fcnn.weights,retain_graph=True)
            if not torch.isfinite(gradient).all() or gradient.norm().item()==0:
                raise RuntimeError('No finite nonzero reconstruction gradient to OSC')
            info['recon_to_fcnn_l2'] = float(gradient.norm())
        total.backward()
        norms = [float(nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True))
                 for m in (r,o)]
        if min(norms) <= 0:
            raise RuntimeError('Missing gradient in a parameter group')
        optimizer.step()
        record = dict(step=step+1,case=idx,zyx=batch[-1],recon=float(recon.detach()),
                      osc=float(aux.detach()),total=float(total.detach()),grad_l2_before_clip=norms)
        info['log'].append(record)
        if step==0 or step+1==args.steps or (step+1)%50==0:
            print(record,flush=True)
    for m,initial,name in zip((r,o),snapshot,('rstar','osc')):
        diff = parameters(m)-initial
        if not torch.isfinite(diff).all() or not torch.any(diff):
            raise RuntimeError('Invalid parameter update: '+name)
        info[name+'_delta_l2'] = float(diff.norm())
    info['fcnn_delta_l2'] = float((o.fcnn.weights.detach()-fc0).norm())
    if info['fcnn_delta_l2']==0:
        raise RuntimeError('OSC shared coefficients did not update')
    if args.device.startswith('cuda'):
        info['peak_allocated_mib'] = round(torch.cuda.max_memory_allocated(args.device)/2**20,1)
    # Export before eval so the Fconv_PCA inference cache is never serialized.
    rpath,opath = args.out/'rstar.pt',args.out/'osc.pt'
    torch.save(dict(stage=2,model_profile=profile,normalization=norm,intensity_domain='mu',
                    state_dict=r.state_dict(),joint_steps=args.steps),rpath)
    torch.save(dict(options=OPTIONS,scale=SCALE,state_dict=o.state_dict(),joint_steps=args.steps),opath)
    with torch.no_grad():
        expected = net.eval()(batch[0])
        rr,nnorm,_,_ = backbone(rpath,args.source,args.device)
        restored = RSTARWithOSC(rr,load_osc(opath,args.device),nnorm).eval()
        actual = restored(batch[0])
        torch.testing.assert_close(actual,expected,atol=1.e-6,rtol=1.e-5)
        info['reload_max_abs_error'] = float(abs(actual-expected).max())
    (args.out/'joint.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    print({k:v for k,v in info.items() if k.endswith(('_l2','_error','_mib'))})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--public',action='store_true')
    group.add_argument('--checkpoint',type=Path)
    ap.add_argument('--source',type=Path,default=DEFAULT_RSTAR)
    ap.add_argument('--raw-profile',choices=['official_v1','pig_ordered_v1'])
    ap.add_argument('--osc',type=Path,default=HOME/'control/prior_1000.pt')
    ap.add_argument('--pair',nargs=2,type=Path,action='append',metavar=('INPUT','GT'),
                    required=True, help='Repeat for each registered training case.')
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--steps',type=int,default=12)
    ap.add_argument('--depth',type=int,default=12)
    ap.add_argument('--side',type=int,default=48)
    ap.add_argument('--lr-rstar',type=float,default=1.e-5)
    ap.add_argument('--lr-osc',type=float,default=1.e-6)
    ap.add_argument('--aux-weight',type=float,default=.0001)
    ap.add_argument('--seed',type=int,default=1214)
    ap.add_argument('--out',required=True,type=Path)
    train(ap.parse_args())
