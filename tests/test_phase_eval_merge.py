import pytest
from rstar_marvel.phase_eval_merge import merge_rows

def test_merge_requires_exact_case_set_and_scanequal_metrics():
    rows=[{'case_id':'a','phases':10,'baseline':{'psnr_db':30.},
           'metrics':{'psnr_db':31.5,'mse':1e-6,'rmse':.001},'delta_psnr_db':1.5},
          {'case_id':'b','phases':11,'baseline':{'psnr_db':32.},
           'metrics':{'psnr_db':33.,'mse':.5e-6,'rmse':.000707},'delta_psnr_db':1.}]
    result=merge_rows(rows,['a','b'],'val',{'checkpoint_sha256':'x'})
    assert result['complete'] and result['scans']==2 and result['phases']==21
    assert result['scan_equal_mean']['psnr_db']==32.25
    assert result['delta_psnr_db']==1.25
    with pytest.raises(ValueError):merge_rows(rows[:1],['a','b'],'val',{})
    with pytest.raises(ValueError):merge_rows(rows+[rows[0]],['a','b'],'val',{})
