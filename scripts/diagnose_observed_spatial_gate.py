"""Validation-label oracle ceiling for spatial strength modulation (not a candidate).

Uses only fixed validation image patches, frozen image base predictions, and GT
for oracle SSE moments. The selected oracle scales are never deployed.
"""
import argparse,json,statistics,math
from pathlib import Path
import numpy as np
from rstar_marvel.observed_data import DATA_ROOT,ObservedBank
from rstar_marvel.observed_stacked import StackedBaseCache
from scripts.cache_observed_parent import sha


def bins(s,base,corr):
    p=s['parent'];f=s['sparse'];t=len(p);cs=s['center'];seq=(slice(None),*cs)
    a=base[seq];p=p[seq];f=f[seq];d=corr[seq];st=np.broadcast_to(s['static'][cs],a.shape)
    def dig(x,edges):return np.searchsorted(np.asarray(edges,np.float32),x,side='right')
    intensity=dig(a,[.05,.25,.5,.75,1.,1.25,1.5,2.]);variance=np.broadcast_to(dig(a.std(0),[.0025,.005,.01,.02,.04,.08,.16]),a.shape)
    mag=dig(np.abs(d),[.0025,.005,.01,.02,.04,.08,.16]);difference=dig(np.abs(f-a),[.01,.025,.05,.1,.2,.4]);static=dig(np.abs(st-a),[.01,.025,.05,.1,.2,.4]);phase=np.broadcast_to(np.minimum((np.arange(t)*5//t),4)[:,None,None,None],a.shape);z=np.broadcast_to(dig(s['coords'][0][cs],[-.6,-.2,.2,.6]),a.shape)
    return {'intensity':(intensity,9),'temporal_std':(variance,8),'correction_magnitude':(mag,8),'sparse_discrepancy':(difference,7),'static_discrepancy':(static,7),'phase':(phase,5),'z_position':(z,5),'intensity_x_temporal':(intensity*8+variance,72),'intensity_x_correction':(intensity*8+mag,72),'temporal_x_correction':(variance*8+mag,64)}


def main(a):
    p=json.loads(a.provenance.read_text());sp=json.loads((DATA_ROOT/'scan_split.json').read_text());selection=sha(a.selection);rows=[]
    for cid in sp['val']:
        bank=ObservedBank(a.banks/f'{cid}.h5',p);cache=StackedBaseCache(a.cache/f'{cid}.h5',bank,selection);row={'case':cid,'a':0.,'n':0,'m':{}}
        for o in bank.fixed:
            s=bank.resident(o);corr=cache.correction(o);base=s['parent']+corr;seq=(slice(None),*s['center']);v=s['valid'][seq];r=(base[seq]-s['target'][seq])[v].astype(np.float64);d=corr[seq][v].astype(np.float64)
            row['a']+=float(r@r);row['n']+=len(r)
            for k,(b,n) in bins(s,base,corr).items():
                x=b[v];m=row['m'].setdefault(k,np.zeros((2,n)));m[0]+=np.bincount(x,weights=r*d,minlength=n);m[1]+=np.bincount(x,weights=d*d,minlength=n)
            bank._resident.pop(o,None);cache._resident.pop(o,None)
        rows.append(row);print('ORACLE',cid,flush=True)
    results={}
    for k in rows[0]['m']:
        # Scan-equal approximate objective. Additional strength in [-1,1].
        b=sum(x['m'][k][0]/x['a'] for x in rows);c=sum(x['m'][k][1]/x['a'] for x in rows);alpha=np.clip(-b/np.maximum(c,1e-20),-1,1)
        gains=[]
        for x in rows:
            bb,cc=x['m'][k];new=x['a']+2*alpha@bb+(alpha*alpha)@cc;gains.append(10*math.log10(x['a']/max(new,1e-20)))
        results[k]={'oracle_gain_db':statistics.mean(gains),'per_scan_gain':gains,'additional_scale':alpha.tolist()}
    out={'scope':'validation_label_oracle_not_deployable','scans':6,'results':results};a.out.write_text(json.dumps(out,indent=2));print({k:v['oracle_gain_db'] for k,v in results.items()},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--selection',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
