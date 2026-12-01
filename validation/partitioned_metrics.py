"""Evaluate disjoint scan partitions and merge using the original scan-equal metric."""
import argparse
import math
from pathlib import Path
from statistics import fmean
from rstar4d.utils.io import atomic_json, read_json, sha256


def partition_cases(rows, parts, part):
    if not 1 <= parts <= len(rows) or not 0 <= part < parts:
        raise ValueError('Invalid scan partition')
    selected=rows[part::parts]
    return selected,{'count':parts,'index':part,'case_ids':[r['case_id'] for r in selected]}


def _partitions(roots,scope,id_key,total):
    protocol=None; assigned={}; summaries={}
    for root in map(Path,roots):
        summary=read_json(root/'summary.json'); p=dict(summary['protocol']); part=p.pop('partition'); index=part['index']
        if summary['scope']!=scope or part['count']!=len(roots) or not 0<=index<len(roots) or index in assigned:
            raise ValueError('Duplicate or incompatible evaluation partition')
        if protocol is None:protocol=p
        if protocol!=p or len(p[id_key])!=total or len(set(p[id_key]))!=total:
            raise ValueError('Partition evaluation protocols differ')
        expected=p[id_key][index::len(roots)]
        if part['case_ids']!=expected or summary['scans']!=len(expected):raise ValueError('Partition scan assignment differs')
        assigned[index]=(root,expected);summaries[index]=summary
    if set(assigned)!=set(range(len(roots))) or not protocol:raise ValueError('Missing scan partitions')
    return protocol,assigned,summaries


def _records(root,ids,keys):
    result={}
    for cid in ids:
        row=read_json(root/f'{cid}.json')
        if row['case_id']!=cid or not row['source_sha256'] or row['phases']<=0 or any(not math.isfinite(float(row[k])) for k in keys):
            raise ValueError('Invalid scan metric record')
        result[cid]=row
    return result


def _means(records,keys):return {k:fmean(float(x[k]) for x in records.values()) for k in keys}


def _sources(assigned):
    return [{'index':i,'summary_sha256':sha256(root/'summary.json'),'path':str(root.resolve())} for i,(root,_) in sorted(assigned.items())]


def _write(out,protocol,summary,records):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    p=out/'protocol.json'
    if p.exists() and read_json(p)!=protocol:raise ValueError('Merged output already has a different protocol')
    for directory,rows in records.items():
        folder=out/directory/'cases';folder.mkdir(parents=True,exist_ok=True)
        for cid,row in rows.items():atomic_json(folder/f'{cid}.json',row)
    atomic_json(p,protocol);atomic_json(out/'summary.json',summary)
    return summary


def merge_validation(roots,out):
    from validation.evaluate_validation import paired_delta
    p,assigned,summaries=_partitions(roots,'direct validation partition, NOT test','case_ids',6)
    labels=p['labels']; keys=p['metric_names']; records={k:{} for k in labels}
    for i,(root,ids) in assigned.items():
        for label in labels:
            rows=_records(root/label/'cases',ids,keys)
            if sum(x['phases'] for x in rows.values())!=summaries[i]['phases']:raise ValueError('Partition phase count differs')
            records[label].update(rows)
    phases=sum(x['phases'] for x in records['host'].values())
    if phases!=61:raise ValueError('Expected all 61 validation phases')
    means={k:_means(v,keys) for k,v in records.items()}
    paired={k:paired_delta(records['host'],v) for k,v in records.items() if k!='host'}
    summary={'scope':'direct full validation, NOT test','scans':6,'phases':phases,'protocol':p,'scan_equal_mean':means,'paired_vs_host':paired,'partition_sources':_sources(assigned)}
    return _write(out,p,summary,records)


def frozen_host_audit(records):
    """Same raw native host volume and valid mask, before any correction."""
    keys=('mse','rmse','psnr_db');raw={}
    for cid,row in records.items():
        a=row.get('frozen_host')
        if not isinstance(a,dict) or a.get('valid_voxels')!=row['valid_voxels'] or any(k not in a or not math.isfinite(float(a[k])) for k in keys):raise ValueError('Frozen host metric support differs or is missing')
        raw[cid]=a
    mean=_means(raw,keys);deltas={cid:float(row['psnr_db'])-float(raw[cid]['psnr_db']) for cid,row in records.items()}
    return {'frozen_host_scan_equal_mean':mean,'calibration_vs_frozen_host_psnr_db':fmean(deltas.values()),'per_scan_calibration_vs_frozen_host_psnr_db':deltas}


def merge_test(roots,out):
    from validation.evaluate_final_test import BASE,METRICS
    p,assigned,summaries=_partitions(roots,'locked final test partition','test_case_ids',13)
    if p['historical_summary_sha256']!=sha256(BASE/'summary.json'):raise ValueError('Historical test summary changed')
    historical=read_json(BASE/'summary.json'); records={};basecases={}
    for i,(root,ids) in assigned.items():
        rows=_records(root/'cases',ids,METRICS)
        if sum(x['phases'] for x in rows.values())!=summaries[i]['phases']:raise ValueError('Partition phase count differs')
        for cid,row in rows.items():
            b=read_json(BASE/'cases'/f'{cid}.json')
            if any(row[k]!=b[k] for k in ('case_id','source_sha256','phases','valid_voxels','ssim_centers')):raise ValueError('Historical test scan or valid metric support differs')
            basecases[cid]=b
        records.update(rows)
    phases=sum(x['phases'] for x in records.values())
    if phases!=131:raise ValueError('Expected all 131 test phases')
    mean=_means(records,METRICS);old=historical['scan_equal_mean']['rstar_stam'];target=old['psnr_db']+3.
    summary={'scope':'locked final full test','scans':13,'phases':phases,'protocol':p,'scan_equal_mean':mean,'historical_rstar_stam':old,'improvement_psnr_db':mean['psnr_db']-old['psnr_db'],'target_psnr_db':target,'target_met':mean['psnr_db']>=target,'per_scan_delta_psnr_db':{cid:r['psnr_db']-basecases[cid]['rstar_stam']['psnr_db'] for cid,r in records.items()},'partition_sources':_sources(assigned)}
    if p.get('audit_frozen_host_psnr'):summary.update(frozen_host_audit(records))
    return _write(out,p,summary,{'':records})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['validation','test'],required=True);p.add_argument('--parts',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();print((merge_validation if a.kind=='validation' else merge_test)(a.parts,a.out))
