"""Merge disjoint complete full-scan score partitions without voxel weighting."""
import math
import statistics

def merge_rows(rows,expected,scope,lock):
    ids=[r['case_id'] for r in rows]
    if len(set(ids))!=len(ids) or set(ids)!=set(expected) or len(ids)!=len(expected):
        raise ValueError('Merged evaluation does not cover exact disjoint scan set')
    keys=('psnr_db','mse','rmse')+ (('ssim',) if lock.get('full_metrics') else ())
    if scope=='test' and not lock.get('full_metrics'):
        raise ValueError('Historical test requires full metrics')
    for r in rows:
        if int(r['phases'])<1 or not all(math.isfinite(float(r['metrics'][k])) for k in keys):
            raise ValueError('Bad scan metric')
        if abs(r['metrics']['psnr_db']-r['baseline']['psnr_db']-r['delta_psnr_db'])>1e-6:
            raise ValueError('Inconsistent paired PSNR delta')
    gain=statistics.mean(r['delta_psnr_db'] for r in rows)
    return {'scope':scope,'scans':len(rows),'phases':sum(r['phases'] for r in rows),'complete':True,'lock':lock,
            'baseline_psnr_db':statistics.mean(r['baseline']['psnr_db'] for r in rows),
            'scan_equal_mean':{k:statistics.mean(r['metrics'][k] for r in rows) for k in keys},
            'delta_psnr_db':gain,'per_scan_delta':{r['case_id']:r['delta_psnr_db'] for r in rows},
            'target_met':gain>=1.}
