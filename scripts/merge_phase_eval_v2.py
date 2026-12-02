"""Merge full-volume validation or historical test partitions for one locks schema."""
from pathlib import Path
import argparse,json
from rstar_marvel.phase_data_v2 import DATA_ROOT
from rstar_marvel.phase_eval_merge import merge_rows

def run(a):
    split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    inventory={x['case_id']:len(x['phase_labels']) for x in json.loads((DATA_ROOT/'inventory.json').read_text())['cases']}
    rows=[];lock=None;repeat_sha=None;seen_part=False
    for part in a.parts:
        summary=json.loads((part/'summary.json').read_text())
        proto=json.loads((part/'protocol.json').read_text())
        if summary['scope']!=a.split or summary['lock']!=proto or (lock is not None and lock!=proto):
            raise ValueError('Partition protocol mismatch')
        part_repeat=summary.get('repeat_selection_sha256')
        if seen_part and part_repeat!=repeat_sha:raise ValueError('Partition final repeat selection mismatch')
        repeat_sha=part_repeat;seen_part=True
        lock=proto
        cases=[json.loads(p.read_text()) for p in (part/'cases').glob('*.json')]
        if len(cases)!=summary['scans'] or sum(r['phases'] for r in cases)!=summary['phases']:
            raise ValueError('Partition not complete')
        for r in cases:
            if r['phases']!=inventory[r['case_id']]:raise ValueError('Unexpected phase count')
        rows.extend(cases)
    result=merge_rows(rows,split[a.split],a.split,lock)
    if repeat_sha is not None:result['repeat_selection_sha256']=repeat_sha
    a.out.mkdir(parents=True,exist_ok=True);(a.out/'cases').mkdir(exist_ok=True)
    for r in rows:(a.out/'cases'/f"{r['case_id']}.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    (a.out/'protocol.json').write_text(json.dumps(lock,indent=2))
    temporary=a.out/'summary.tmp'
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False));temporary.replace(a.out/'summary.json')
    print(result,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['val','test'],required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--parts',type=Path,nargs='+',required=True)
    run(p.parse_args())
