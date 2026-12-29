from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.apia_afa import crutch
from core.architecture.timber_monuments import builder


def fit(parts):
    left,right,beam,packer,*plies = parts
    np.testing.assert_allclose(beam.bounds,[[-3,26,-.55],[3,27.15,.55]])
    np.testing.assert_allclose(packer.bounds,[[-.18,27.15,-.55],[.18,27.375,.55]])
    for post,s in [(left,-1),(right,1)]:
        for x,y,z in product([-.43,-.19,.19,.43],[25.24,25.46],[0,1.1]):
            assert np.linalg.norm(post.vertices-[x,y,s*z],axis=1).min()<1e-8
        for x in (-.68,.68):
            assert np.linalg.norm(post.vertices-[x,26,s*.55],axis=1).min()<1e-8
    for x,bundle in [(-.31,plies[:3]),(.31,plies[3:])]:
        v = np.array([m.vertices.reshape(-1,8,3) for m in bundle])
        through = v[:,72:121]
        assert abs(through[...,0]-x).max()<.12
        assert abs(through[...,1]-25.35).max()<.11
        assert through[...,2].min()<=-1.19 and through[...,2].max()>=1.19
        centers = v.mean(axis=2)
        np.testing.assert_allclose(centers.mean(axis=0)[:,0],x,atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(centers-np.roll(centers,1,axis=0),axis=2),.055*3**.5)


@pytest.mark.parametrize('i,d',list(product(range(10),range(3))))
def test_damage(i,d):
    parts = [m for _,m in crutch()]
    parts[i].apply_translation(np.eye(3)[d]*.04)
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('turns',[6,9,12])
def test_lay(turns):
    parts = [m for _,m in crutch(turns)]
    fit(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    for m in parts[4:]:
        assert m.euler_number==0
        assert m.bounds[1,1]<27.43
    assert parts[0].volume==pytest.approx(1.36*(26-.5)*1.1-2*.24*.22*1.1)


def test_council():
    c = Counter(r for r,m in builder('apia_afa')())
    assert c['breadfruit']==18 and c['spine']==9 and c['coir']==18
    assert c['rib']==2160 and c['cushion']==180 and c['tread']==72
    assert c['leaf']+c['palm']+c['straw']+c['russet']==21600+240
