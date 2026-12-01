import numpy as np
import pytest
import torch
from rstar_marvel.observed_stacked import StackedObservedRefiner, predict_stacked_volume, STACK_SCHEMA


def test_stack_starts_at_exact_frozen_base_and_learns_residual():
    torch.manual_seed(3)
    base=torch.rand(4,4,8,8); parent=base+.02; sparse=base+.1; static=base.mean(0)
    coords=torch.zeros(3,*static.shape)
    m=StackedObservedRefiner(width=8,max_residual=.15)
    out,shared=m(base,parent,sparse,static,[1,3],coords,return_shared=True)
    torch.testing.assert_close(out,base[[1,3]],rtol=0,atol=0)
    assert torch.count_nonzero(shared)==0
    (out-base[[1,3]]-.01).square().mean().backward()
    assert m.phase_net.head.bias.grad.abs().sum()>0
    assert m.common_net.head.bias.grad.abs().sum()>0
    with pytest.raises(ValueError):m(base,parent,sparse,static,[4],coords)


def test_stack_full_volume_identity_and_strict_inputs():
    rng=np.random.default_rng(2); base=rng.random((3,5,9,10),dtype=np.float32)
    observed={'base':base,'parent':base+.03,'sparse':base+.1,'static':base.mean(0)}
    m=StackedObservedRefiner(width=8)
    delta,stats=predict_stacked_volume(m,observed,device='cpu',amp=False,core=(3,5,5),halo=(1,1,1),target_batch=2,shift_tta=True)
    np.testing.assert_array_equal(delta,np.zeros_like(base))
    assert stats['coverage']==1 and stats['tiles']>1
    with pytest.raises(ValueError):predict_stacked_volume(m,{**observed,'target':base},device='cpu')


def test_stack_cache_binds_exact_bank_and_frozen_selection(tmp_path):
    import json,h5py
    from types import SimpleNamespace
    from rstar_marvel.observed_stacked import StackedBaseCache,cache_recipe
    o=(np.int64(0),np.int64(0),np.int64(0))
    bank=SimpleNamespace(cid='x',split='train',origins=(o,),phases=(1,2),shape=(3,5,6),lookup={o:0})
    f=tmp_path/'x.h5';d=np.ones((1,2,3,5,6),np.float16)*.025
    with h5py.File(f,'w') as h:
        h.attrs['recipe']=json.dumps(cache_recipe(bank,'frozen'));h['correction']=d
    cache=StackedBaseCache(f,bank,'frozen');np.testing.assert_array_equal(cache.correction(o),d[0].astype(np.float32))
    with pytest.raises(ValueError):StackedBaseCache(f,bank,'other')
    with h5py.File(f,'a') as h:h['target']=d
    with pytest.raises(ValueError):StackedBaseCache(f,bank,'frozen')
