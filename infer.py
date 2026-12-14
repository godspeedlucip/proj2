"""Run paired Stage II baselines and the official OSCNet -> RSTAR pipeline."""
from pathlib import Path
import argparse
import hashlib
import json
import time
import h5py
import numpy as np
import tifffile as tf
import torch
from PIL import Image
from cases import HOME,VIEW,REAL,DATA,save
from model import DEFAULT_RSTAR,rstar_api,load_osc,preprocess


def load_real(cycle):
    d=DATA/'联影-重建-无导丝'/'result'/cycle
    items=sorted(d.glob('phase_*_512X512X*.raw'))
    assert len(items)=={'cycle1':11,'cycle2':10}[cycle]
    prior=tf.imread(REAL/'prior.tif')
    v=np.empty((len(items),*prior.shape),np.float32)
    for i,f in enumerate(items):
        assert f.name.startswith(f'phase_{i+1:02d}_')
        raw=np.memmap(f,dtype='<i2',mode='r').reshape(-1,512,512)
        v[i]=raw[30:286,26:314,120:408]*np.float32(.00002)
    for z in [0,112,113,170,210,255]:
        with Image.open(VIEW/cycle/'slices'/f'z{z:03d}.png') as image:
            grid=np.asarray(image.convert('L')).reshape(-1,288,4,288)
        for actual,code in [(prior[z],grid[0,:,0]),(v[:,z],grid[1:,:,2])]:
            if abs(actual.clip(0,.05)*5100-code).max()>.501:
                raise ValueError(f'Inconsistent PNG vs raw for {cycle} z={z}')
    return v,prior


def backbone(path,source,device,profile=None):
    create,predict=rstar_api(source)
    obj=torch.load(path,map_location='cpu',weights_only=True)
    if 'state_dict' in obj:
        if obj.get('stage')!=2 or obj.get('intensity_domain','mu')!='mu':
            raise ValueError('Expected Stage II, physical mu')
        if profile is not None and obj['model_profile']!=profile:
            raise ValueError('Supplied profile conflicts with metadata')
        config=obj['normalization']
        profile=obj['model_profile']
        weights=obj['state_dict']
    else:
        if not profile:
            raise ValueError('Specify --raw-profile for a raw state dict. This assumes mu / 0.02.')
        config={'scale':.02,'offset':0.}
        weights=obj
    m=create(2,profile)
    m.load_state_dict(weights,strict=True)
    return m.to(device).eval(),config,profile,predict


def run(args):
    torch.set_num_threads(4)
    path=args.checkpoint
    if args.public:
        path=args.source/'RSTAR/githubcode/checkpoints/checkpoints_Tetris2.pth'
        args.raw_profile='official_v1'
    target=args.out
    if target.exists() and any(target.iterdir()):
        raise FileExistsError('Choose a new output directory')
    m,norm,profile,predict=backbone(path,args.source,args.device,args.raw_profile)
    target.mkdir(exist_ok=True,parents=True)
    osc=load_osc(args.osc,args.device)
    start=time.time()
    cached=None
    for key in args.cycle if not args.h5 else ['case']:
        if args.h5:
            with h5py.File(args.h5,'r') as f:
                cbct=f['cbct'][:].astype('f4')
                p=f['prior'][:].astype('f4')
        else:
            cbct,p=load_real(key)
        if cached is None or not np.array_equal(p,cached[0]):
            cached=(p,preprocess(osc,p))
            save(target/'prior_x.tif',cached[1])
        q=cached[1]
        meta=dict(source=str(args.h5 or key),checkpoint=path.name,public=args.public,profile=profile,
                  checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  osc_sha256=hashlib.sha256(args.osc.read_bytes()).hexdigest(),normalization=norm,
                  shape=list(cbct.shape),tile=args.tile,overlap=args.overlap,amp=not args.fp32,
                  output='full OSCNet ListX[-1] into second channel',device=args.device)
        folder=target/key
        folder.mkdir(exist_ok=True)
        (folder/'config.json').write_text(json.dumps(meta,indent=2))
        print('start',key,cbct.shape,round(time.time()-start,1),flush=True)
        for tag,pr in [('baseline',p),('osc',q)]:
            out=predict(m,cbct,pr,norm,mode='tiled',tile=args.tile,overlap=args.overlap,
                        device=args.device,amp=not args.fp32)
            for i,vol in enumerate(out):
                save(folder/tag/f'phase_{i+1:02d}.tif',vol)
            print(tag,key,round(time.time()-start,1),flush=True)
            del out
        del cbct


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--public',action='store_true',help='explicitly use the public respiratory checkpoint')
    group.add_argument('--checkpoint',type=Path)
    ap.add_argument('--source',type=Path,default=DEFAULT_RSTAR)
    ap.add_argument('--raw-profile',choices=['pig_ordered_v1','official_v1'])
    ap.add_argument('--osc',type=Path,default=HOME/'control/prior_1000.pt')
    ap.add_argument('--cycle',nargs='+',choices=['cycle1','cycle2'],default=['cycle1','cycle2'])
    ap.add_argument('--h5',type=Path,help='Alternate TZYX cbct and ZYX prior in mm^-1, same spacing')
    ap.add_argument('--tile',nargs=3,type=int,default=(12,288,288))
    ap.add_argument('--overlap',nargs=3,type=int,default=(6,0,0))
    ap.add_argument('--fp32',action='store_true')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--device',default='cuda')
    run(ap.parse_args())
