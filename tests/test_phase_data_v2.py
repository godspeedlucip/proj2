import numpy as np
from rstar_marvel.phase_data_v2 import PhaseScan,crop_regions

def test_preload_keeps_halo_center_and_copies_only_crop():
    scan=PhaseScan.__new__(PhaseScan)
    scan.shape=(36,100,104)
    scan.spacing=np.array([.375,.48,.48],np.float32)
    scan.coeffs=(1.,0.)
    scan.fractions=np.array([.5,.5],np.float32)
    scan._resident={}
    p=np.arange(2*np.prod(scan.shape),dtype=np.float32).reshape(2,*scan.shape)
    static=p[0]
    arrays=dict(parent=p,sparse=p*2,parts=p.astype(np.float32),target=p*.02,
                valid=np.ones_like(p,dtype=bool),static=static,raw=static)
    scan.full_arrays=lambda:arrays
    origin=(16,35,40)
    scan.preload([origin])
    sample=scan.resident(origin)
    region,center=crop_regions(origin,scan.shape)
    np.testing.assert_array_equal(sample['parent'],p[(slice(None),*region)])
    np.testing.assert_allclose(sample['target'],p[(slice(None),*region)],rtol=1e-6)
    assert sample['center']==center
    assert not np.shares_memory(sample['parent'],p)
    assert sample['parent'].shape==(2,32,96,96)

def test_scan_balanced_weights_limit_high_error_dominance():
    from rstar_marvel.phase_data_v2 import scan_loss_weights
    weights=scan_loss_weights({'a':1e-6,'b':2e-6,'outlier':1e-4})
    assert weights['a']==2.
    assert weights['b']==1.
    assert weights['outlier']==.25

def test_packed_bank_roundtrip_observed_training_arrays(tmp_path):
    from rstar_marvel.phase_data_v2 import write_packed_bank,load_packed_bank
    scan=PhaseScan.__new__(PhaseScan)
    scan.cid='case';scan.split='train';scan.shape=(36,100,104)
    scan.spacing=np.array([.375,.48,.48],np.float32);scan.coeffs=(1.,0.)
    scan.fractions=np.array([.5,.5],np.float32)
    scan.report={'parent_sha256':'p','calibration_sha256':'c'}
    scan._resident={}
    shape=(32,96,96); origin=(10,20,30)
    _,center=crop_regions(origin,scan.shape)
    seq=np.zeros((2,*shape),np.float32)
    s={'parent':seq,'sparse':seq+.1,'target':seq+.2,'parts':seq,
       'static':seq[0],'raw':seq[0],'valid':np.ones_like(seq,dtype=bool),
       'center':center,'origin':origin,'spacing':scan.spacing,'fractions':scan.fractions,
       'coefficients':scan.coeffs,'coords':np.zeros((3,*shape),np.float32)}
    scan._resident[origin]=s
    path=tmp_path/'bank.h5'
    write_packed_bank(scan,[origin],path)
    scan._resident={}
    load_packed_bank(scan,[origin],path)
    out=scan._resident[origin]
    np.testing.assert_array_equal(out['target'],s['target'])
    np.testing.assert_array_equal(out['sparse'],s['sparse'])
    assert out['center']==center
    assert out['parent'].shape==seq.shape
