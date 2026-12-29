from collections import Counter
import numpy as np
import pytest
from core.architecture.roskilde_skib import saddle, members, bent
from core.architecture.timber_monuments import builder


def fit(parts):
    left,right,head,key = parts
    for m,xs in zip(parts, [(-1,-.6),(.6,1),(-.6,.6)]):
        for x in xs:
            for p in key.vertices:
                y = p[1] if p[1]<.25 else p[1]+.08*(x-p[0])
                assert np.linalg.norm(m.vertices-[x,y,p[2]],axis=1).min()<1e-8
    assert np.allclose(key.bounds[:,0],[-1.32,1.32])
    assert all(m.is_volume for m in parts)


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in saddle()]
    fit(parts)
    parts[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock_and_shoulders():
    parts = [m for _,m in saddle()]
    assert sum(m.volume for m in parts)==pytest.approx(2*.7*4+2*.65*.68+.6*.65*.68+.64*.24*.26)
    parts[-1].vertices[parts[-1].vertices[:,1]>.25,1]=.43
    with pytest.raises(AssertionError):
        fit(parts)
    ribs = [m for r,m in bent(34) if r=='rib']
    for side in (ribs[:40],ribs[40:]):
        for a,b in zip(side,side[1:]):
            assert (np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2).min(1)<1e-8).sum()==4


def test_five_naves():
    assert builder('roskilde_skib') is members
    c = Counter(r for r,m in members())
    assert c['key']==c['saddle']==111 and c['keel']==222
    assert c['rib']==8880 and c['prow']==110
    assert c['tar']+c['sea']+c['ochre']==35520
