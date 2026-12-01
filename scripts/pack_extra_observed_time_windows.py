"""Materialize additional train spatial cores of the same original time bins."""
import argparse,fcntl,json,os,random,time
from pathlib import Path
from rstar_marvel.observed_data import DATA_ROOT,ObservedBank
from rstar_marvel.observed_time_windows import pack_extra_time_window_bank,ExtraTimeWindowBank

def main(a):
    p=json.loads(a.provenance.read_text());sp=json.loads((DATA_ROOT/'scan_split.json').read_text());ids=sp['train'][a.part::a.parts]
    if a.limit:ids=ids[:a.limit]
    for i,cid in enumerate(ids):
        st=time.monotonic();b=ObservedBank(a.banks/f'{cid}.h5',p);path=a.out/f'{cid}.h5'
        if b.split!='train' or b.cid!=cid:raise ValueError('Not train scan')
        pool=[o for o in b.origins if o not in b.fixed];rng=random.Random(f'{a.seed}:{cid}');origins=tuple(rng.sample(pool,min(a.count,len(pool))))
        # Stratified target gates of the existing clinical acquisition sequence.
        t=len(b.phases);edges=[round(j*t/a.targets) for j in range(a.targets+1)];targets=tuple(rng.randrange(edges[j],edges[j+1]) for j in range(a.targets))
        if path.exists():w=ExtraTimeWindowBank(path,b,p)
        else:w=pack_extra_time_window_bank(b,DATA_ROOT/'cases'/cid,path,p,origins,targets,progress=lambda j,k,t:print('EXTRA PHASE',cid,j,k,t,'seconds',round(time.monotonic()-st,1),flush=True))
        if w.origins!=origins or w.targets!=targets:raise ValueError('Extra data recipe differs')
        print('EXTRA WINDOW DONE',i+1,len(ids),cid,len(w.origins),len(w.targets),'seconds',round(time.monotonic()-st,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--count',type=int,default=8);p.add_argument('--targets',type=int,default=4);p.add_argument('--seed',type=int,default=7026);p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1);p.add_argument('--limit',type=int,default=0);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not 1<=a.targets<=10 or not 1<=a.count<=20 or not 0<=a.part<a.parts:raise ValueError('Invalid extra bank request')
    with (a.out/f'pack_{a.part}.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/f'pack_{a.part}.pid').write_text(str(os.getpid()));main(a)
