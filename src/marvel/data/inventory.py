from collections import Counter
from pathlib import Path
import json
import re

import nibabel as nib
import numpy as np

SUBJECT = re.compile(r'(?:Control|Stent)_\d+_\d+$')


def inspect_pig_dataset(root: Path) -> dict:
    root = Path(root).resolve()
    if not root.is_dir(): raise NotADirectoryError(root)
    cts = sorted(root.rglob('*_ct.nii.gz'))
    masks = sorted(root.rglob('*_mask.nii.gz'))
    records, issues = [], []
    shapes, series = Counter(), Counter()
    for p in cts:
        rel = p.relative_to(root)
        candidates = list(dict.fromkeys(s for s in rel.parts if SUBJECT.fullmatch(s)))
        flags = []
        if len(candidates) != 1: flags.append('ambiguous_subject' if candidates else 'missing_subject')
        mask = p.with_name(p.name.replace('_ct.nii.gz', '_mask.nii.gz'))
        if not mask.exists(): flags.append('missing_mask')
        else: flags.append('mask_semantics_unknown')
        record = {'record_type': 'pig_inventory', 'path': str(rel), 'subject_candidates': candidates,
                  'subject_id': candidates[0] if len(candidates) == 1 else None,
                  'series_id': str(rel.parent), 'frame_name': p.name, 'target_phase': None, 'mask_semantics': None,
                  'mask_path': str(mask.relative_to(root)) if mask.exists() else None, 'issues': flags}
        try:
            n = nib.load(p)
            spatial_unit, time_unit = n.header.get_xyzt_units()
            record.update(shape=list(n.shape), spacing_header=[float(v) for v in n.header.get_zooms()],
                          affine=n.affine.tolist(), axis_codes=list(nib.aff2axcodes(n.affine)),
                          spatial_unit=spatial_unit, time_unit=time_unit, intensity_unit=None, dtype=str(n.get_data_dtype()))
            shapes[str(tuple(n.shape))] += 1
            if spatial_unit == 'unknown': flags.append('unknown_units')
            flags.append('phase_and_intensity_unverified')
            if mask.exists():
                try:
                    label = nib.load(mask)
                    aligned = label.shape == n.shape and np.allclose(label.affine, n.affine)
                    record['mask_grid_matches'] = bool(aligned)
                    if not aligned: flags.append('mask_grid_mismatch')
                except Exception as exc:
                    flags.append('mask_header_error'); record['mask_error'] = str(exc)
        except Exception as exc:
            flags.append('header_error'); record['header_error'] = str(exc)
        series[str(rel.parent)] += 1
        records.append(record)
        if flags: issues.append({'path': str(rel), 'issues': flags})
    subjects = sorted(set(c for r in records for c in r['subject_candidates']))
    return {'root': str(root), 'read_mode': 'headers_only',
            'counts': {'ct': len(cts), 'mask': len(masks), 'series': len(series), 'candidate_subjects': len(subjects),
                       'transformation_files': len(list(root.rglob('FinalTransformation.txt')))},
            'subjects': subjects, 'shape_counts': dict(shapes), 'series_counts': dict(series),
            'frames_per_series': dict(Counter(series.values())),
            'ct_compressed_gib': sum(p.stat().st_size for p in cts)/1024**3, 'records': records, 'issues': issues}


def write_inventory(report: dict, output_dir: Path) -> None:
    root, output = Path(report['root']).resolve(), Path(output_dir).resolve()
    if output == root or output.is_relative_to(root): raise ValueError('output cannot be inside source data directory')
    output.mkdir(parents=True, exist_ok=True)
    (output/'inventory.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    (output/'issues.json').write_text(json.dumps(report['issues'], indent=2, ensure_ascii=False), encoding='utf-8')
    (output/'candidate_manifest.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in report['records']), encoding='utf-8')
