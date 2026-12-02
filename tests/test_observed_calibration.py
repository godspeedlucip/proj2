import numpy as np
from rstar_marvel.observed_calibration import residual_moments,psnr_at_scale,choose_validation_scale

def test_physical_residual_moments_and_scan_equal_scale():
    p=np.array([[[[.01,.02]]]],np.float32)
    y=np.array([[[[.02,.03]]]],np.float32)
    q=p+2*(y-p)
    valid=np.ones_like(p,dtype=bool)
    m=residual_moments(p,q,y,valid)
    expected=np.mean((p+.5*(q-p)-y)**2)
    assert abs((m['a']+m['b']+m['c']*.25)/m['n']-expected)<1e-10
    r=choose_validation_scale([m],candidates=[.25,.5,1.])
    assert r['scale']==.5
    assert psnr_at_scale(m,.5)>psnr_at_scale(m,1.)

def test_joint_residual_moments_exact_and_validation_scale():
    from rstar_marvel.observed_calibration import joint_residual_moments,joint_psnr_at_scale,choose_joint_validation_scale
    base=np.array([[[[.01,.02,.03]]]],np.float32)
    fine=base+np.array([[[[.004,0,.002]]]],np.float32)
    coarse=np.array([[[[0,.006,-.002]]]],np.float32)
    target=base+.5*(fine-base)+.75*coarse
    roi=np.array([[[[True,True,True]]]])
    m=joint_residual_moments(base,fine,coarse,target,roi)
    for a,b in ((0,0),(.5,.5),(1,1)):
        mse=np.mean((base+a*(fine-base)+b*coarse-target)**2)
        expected=10*np.log10(.05**2/mse)
        assert abs(joint_psnr_at_scale(m,a,b)-expected)<1e-4
    r=choose_joint_validation_scale([m],candidates=(0,.5,.75,1))
    assert r['fine_scale']==.5 and r['coarse_scale']==.75

def test_ensemble_coefficient_selection_uses_joint_covariance():
    from rstar_marvel.observed_calibration import choose_ensemble_coefficients
    e=np.array([-1.,-2.,-1.]);d=np.array([[2.,0.,0.],[0.,4.,2.]])
    m={'a':float(e@e),'b':(d@e).tolist(),'c':(d@d.T).tolist(),'n':len(e)}
    choice=choose_ensemble_coefficients([m],step=.25)
    assert choice['coefficients']==[.5,.5] and choice['weights']==[.5,.5]

def test_multi_residual_moments_recovers_three_complementary_strengths():
    from rstar_marvel.observed_calibration import multi_residual_moments,choose_multi_residual_scales
    p=np.full((1,1,1,3),.02,np.float32)
    ds=[np.array([[[[.005,0,0]]]],np.float32),np.array([[[[0,.004,0]]]],np.float32),np.array([[[[0,0,.008]]]],np.float32)]
    y=p+.5*ds[0]+ds[1]+.25*ds[2];mask=np.ones_like(p,dtype=bool)
    r=choose_multi_residual_scales([multi_residual_moments(p,ds,y,mask)],candidates=(0,.25,.5,1.))
    assert r['scales']==[.5,1.,.25]


def test_joint_candidate_search_preserves_incumbent_and_bounds():
    from rstar_marvel.observed_calibration import choose_joint_candidate_weights
    # Independent residual directions: best nonnegative coefficients (.5,.5,.25).
    m={'a':10.,'b':[-2.,-2.,-1.], 'c':[[4.,0.,0.],[0.,4.,0.],[0.,0.,4.]],'n':100}
    r=choose_joint_candidate_weights([m],fine_count=2,incumbent=[.5,.25,.25])
    assert r['coefficients']==[.5,.5,.25]
    assert r['gain_over_incumbent_db']>0
    assert abs(sum(r['fine_weights'])-1.)<1e-12


def test_final_repeat_selection_requires_complete_stronger_validation_and_exact_lock():
    import copy,pytest
    from rstar_marvel.observed_calibration import validate_final_repeat_selection
    first={'validation_gain':.925}
    val={'scope':'val','complete':True,'scans':6,'phases':61,'delta_psnr_db':1.051,
         'lock':{'schema':'image','parent_sha256':'parent','repeat_design':True,'first_selection_sha256':'first'}}
    record={'schema':'observed_final_historical_repeat_v1','first_selection_sha256':'first',
            'validation_sha256':'val','validation_gain':1.051,'lock':val['lock'],
            'test_used_for_selection':False,'repeat_not_independent':True,
            'selection_basis':'final strongest complete validation'}
    assert validate_final_repeat_selection(first,val,record,'first','val') is None
    for key,bad in [('validation_sha256','wrong'),('first_selection_sha256','wrong'),('test_used_for_selection',True),('repeat_not_independent',False),('validation_gain',1.2),('lock',{}),('selection_basis','')]:
        v=copy.deepcopy(record);v[key]=bad
        with pytest.raises(ValueError):validate_final_repeat_selection(first,val,v,'first','val')
    for key,bad in [('complete',False),('scans',5),('phases',60),('scope','test')]:
        v=copy.deepcopy(val);v[key]=bad
        with pytest.raises(ValueError):validate_final_repeat_selection(first,v,record,'first','val')
    v=copy.deepcopy(val);v['delta_psnr_db']=1.01;r=copy.deepcopy(record);r['validation_gain']=1.01
    with pytest.raises(ValueError):validate_final_repeat_selection(first,v,r,'first','val')
