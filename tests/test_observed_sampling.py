import numpy as np
from rstar_marvel.observed_sampling import choose_expanded_origins


def test_expanded_sampling_is_deterministic_distinct_and_preserves_fixed():
    shape=(40,48,48);factor=(4,2,2);core=(8,16,16);grid=(10,24,24)
    w=np.ones(grid,np.float32);e=np.zeros(grid,np.float32);e[:,8:16,8:16]=1
    fixed=((0,0,0),);existing=(*fixed,(8,8,8),(16,16,16))
    a=choose_expanded_origins(shape,e,w,existing,fixed,12,77,core=core,factor=factor)
    b=choose_expanded_origins(shape,e,w,existing,fixed,12,77,core=core,factor=factor)
    assert a==b and a[0]==fixed[0] and len(set(a))==12
    assert not set(a[1:])&set(existing)
    assert all(all(0<=x<=n-c for x,n,c in zip(o,shape,core)) for o in a)
