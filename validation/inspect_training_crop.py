"""Read-only diagnostics for a high-error, deterministically reproduced train crop."""
import argparse
import math
import os
from pathlib import Path
import torch
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.data.sampling import PatchDataset
from rstar4d.models import model_from_checkpoint,forward_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,sha256


def inspect(checkpoint,out,gpu,epoch,draw):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    torch.set_num_threads(4);ck=load_checkpoint(checkpoint,False);cfg=ck['config'];manifest=Path(ck['manifest']);split=ck['split'];rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if ck['data_snapshot']!=snapshot(rows,split):raise ValueError('Data changed')
    train=[r for r in rows if str(r['animal_id']) in split['train']];item=PatchDataset(train,cfg,2,epoch,88,balanced_cases=True)[draw];row=next(r for r in train if r['case_id']==item['case_id'])
    x=item['input'][None].cuda();gt=item['target'][None].cuda();mask=item['valid'][None].cuda();model=model_from_checkpoint(ck).cuda().eval()
    with torch.inference_mode(),torch.autocast('cuda',enabled=cfg['amp']):base=forward_volume(model,x).float()
    peak=(cfg['loss']['window'][1]-cfg['loss']['window'][0])/cfg['normalization']['scale']
    def stats(v):
        a=v[mask].float();return {'mean':float(a.mean()),'std':float(a.std(unbiased=False)),
            'quantiles_0_01_10_50_90_99_100':torch.quantile(a,a.new_tensor([0.,.01,.1,.5,.9,.99,1.])).cpu().tolist(),'fraction_above_peak':float((a>peak).float().mean()),'fraction_negative':float((a<0).float().mean())}
    def compare(v):
        e=(v-gt)[mask].float();a=v[mask].float();b=gt[mask].float();a=a-a.mean();b=b-b.mean();mse=float(e.square().mean())
        return {'mse':mse,'mae':float(e.abs().mean()),'bias':float(e.mean()),'psnr_db':10*math.log10(peak**2/max(mse,1e-20)),
                'correlation':float((a*b).mean()/(a.square().mean().sqrt()*b.square().mean().sqrt()).clamp_min(1e-8))}
    e=base-gt;energy=e.square()*mask;common=(e*mask).sum(2,keepdim=True)/mask.sum(2,keepdim=True).clamp_min(1);total=float(energy.sum())
    zones={}
    for name,m in (('gt_below_0_1',gt<.1),('gt_0_1_to_0_5',(gt>=.1)&(gt<.5)),('gt_0_5_to_1',(gt>=.5)&(gt<1)),('gt_1_to_peak',(gt>=1)&(gt<=peak)),('gt_above_peak',gt>peak)):
        count=int((m&mask).sum());zones[name]={'valid_count':count,'error_energy_fraction':float(energy[m&mask].sum())/max(total,1e-12)}
    per_phase=[{'phase':i,'gt_mean':float(gt[:,:,i][mask[:,:,i]].mean()),'host_mean':float(base[:,:,i][mask[:,:,i]].mean()),
                'host_mse':float(e[:,:,i][mask[:,:,i]].square().mean())} for i in range(gt.shape[2]) if mask[:,:,i].any()]
    result={'scope':'training crop only, no data changes','checkpoint_sha256':sha256(checkpoint),'case_id':item['case_id'],'epoch':epoch,'draw':draw,
        'origin':item['origin'].tolist(),'shape':list(x.shape),'valid_fraction':float(mask.float().mean()),'metadata':row['metadata'],
        'intensity_stats':{'gt':stats(gt),'phase_fdk':stats(x[:,:1]),'static_prior':stats(x[:,1:2]),'host':stats(base)},
        'vs_gt':{'phase_fdk':compare(x[:,:1]),'static_prior':compare(x[:,1:2]),'host':compare(base)},'common_error_fraction':float((common.square()*mask).sum())/max(total,1e-12),
        'error_by_gt_intensity':zones,'per_phase':per_phase}
    out.parent.mkdir(parents=True,exist_ok=True);atomic_json(out,result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--epoch',type=int,required=True);p.add_argument('--draw',type=int,required=True);a=p.parse_args();inspect(a.checkpoint,a.out,a.gpu,a.epoch,a.draw)
