"""Render a reproducible training curve from the final per-epoch history."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(run):
    run=Path(run);status=json.loads((run/'status.json').read_text());n=status['completed_epoch']
    rows=[json.loads((run/f'epoch_{i:04d}.json').read_text()) for i in range(1,n+1)]
    x=np.array([r['epoch'] for r in rows]);stage=np.array([r['stage'] for r in rows])
    train=np.array([r['train_loss'] for r in rows]);val=np.array([r['validation_loss'] for r in rows]);lr=np.array([r['learning_rate'] for r in rows])
    best=json.loads((run/'best.json').read_text())
    fig,(ax,lr_ax)=plt.subplots(2,1,figsize=(12,7),height_ratios=[3,1],sharex=True,layout='constrained')
    colors=['#2166AC','#C35526']
    for values,color,label in [(train,colors[0],'Train'),(val,colors[1],'Validation')]:
        ax.plot(x,values,color=color,alpha=.25,lw=.8,label=f'{label} per epoch')
        for st in np.unique(stage):
            mask=stage==st; xx=x[mask];yy=values[mask];w=min(30,len(yy));mean=np.convolve(yy,np.ones(w)/w,'valid')
            if len(xx)>=w:ax.plot(xx[w-1:],mean,color=color,lw=2.1,label=f'{label} 30-epoch mean' if st==2 else None)
    ax.axvline(10.5,color='0.4',ls='--',lw=1.1);ax.text(12,ax.get_ylim()[1]*.96,'Joint reconstruction loss',fontsize=9,va='top')
    for start in (n-89,n-59,n-29):
        ax.axvspan(start-.5,start+29.5,color='#4B9560',alpha=.07)
    ax.axvline(n,color='#32734A',lw=1.4,ls='--',label=f'Converged at epoch {n}')
    ax.scatter([best['epoch']],[best['validation_loss']],c=colors[1],edgecolor='white',s=40,zorder=5,label=f'Best sampled val (epoch {best["epoch"]})')
    ax.set_ylabel('Total objective loss');ax.set_title('RSTAR–MARVEL | heart_main gt_direct training');ax.grid(alpha=.15);ax.legend(loc='upper right',ncols=2,fontsize=8)
    lr_ax.plot(x,lr,color='#53618B',lw=2);lr_ax.axvline(n,color='#32734A',lw=1.4,ls='--');lr_ax.set_ylabel('Learning rate');lr_ax.set_xlabel('Epoch');lr_ax.grid(alpha=.15)
    lr_ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0));lr_ax.set_xlim(1,n)
    fig.savefig(run/'loss_curves.png',dpi=180);plt.close(fig)
    print('Saved',run/'loss_curves.png')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');main(p.parse_args().run)
