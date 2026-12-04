import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest


def test_inventory_readonly_and_ambiguities(tmp_path):
    from marvel.data.inventory import inspect_pig_dataset, write_inventory
    root = tmp_path/'pig'
    normal = root/'AHFP-Round-1'/'Control_1_7569'/'Heart_with_contrast_back'
    nested = root/'AHFP-Round-5'/'Stent_3_7550'/'Stent_2_7596'/'Heart_with_contrast_stomach'
    for p in (normal, nested):
        p.mkdir(parents=True)
        nib.save(nib.Nifti1Image(np.zeros((4, 5, 6), np.int16), np.eye(4)), p/'IM00011_ct.nii.gz')
    nib.save(nib.Nifti1Image(np.ones((4, 5, 6), np.uint8), np.eye(4)), normal/'IM00011_mask.nii.gz')
    files = list(root.rglob('*.nii.gz'))
    before = {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
    r = inspect_pig_dataset(root)
    assert r['counts']['ct'] == 2 and r['counts']['mask'] == 1
    record = next(v for v in r['records'] if len(v['subject_candidates']) > 1)
    assert record['subject_id'] is None and 'ambiguous_subject' in record['issues']
    assert all(v['target_phase'] is None for v in r['records'])
    assert all(v['mask_semantics'] is None for v in r['records'])
    after = {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
    assert before == after
    with pytest.raises(ValueError, match='source'): write_inventory(r, root/'output')
    write_inventory(r, tmp_path/'out')
    assert (tmp_path/'out'/'candidate_manifest.jsonl').is_file()


def test_inventory_header_error_is_reported(tmp_path):
    from marvel.data.inventory import inspect_pig_dataset
    (tmp_path/'bad_ct.nii.gz').write_bytes(b'broken')
    r = inspect_pig_dataset(tmp_path)
    assert r['counts']['ct'] == 1
    assert 'header_error' in r['records'][0]['issues']
