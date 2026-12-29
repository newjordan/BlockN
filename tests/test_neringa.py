from collections import Counter
import numpy as np
import pytest
from core.architecture.neringa import partners, sail
from core.architecture.timber_monuments import builder


def fit(parts):
    mast,left,right,*keys = parts
    for i,key in enumerate(keys):
        side = (left,right)[i//4]
        for start in (0,4):
            p,q,t,b = key.vertices[start:start+4]
            assert np.linalg.norm(mast.vertices[:,[0,2]]-p[[0,2]],axis=1).min()<1e-8
            assert np.allclose(q-p,[0,1,0])
            k = i%4+start//4
            np.testing.assert_allclose(side.vertices[k*4:k*4+2],[b,t],atol=1e-9)
            np.testing.assert_allclose(key.vertices[4:],keys[(i+1)%8].vertices[:4],atol=1e-9)
    assert mast.bounds[0,1]==pytest.approx(.4)


@pytest.mark.parametrize('index',range(11))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in partners(40)]
    fit(parts)
    parts[index].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_fill():
    mast,*ring = [m for _,m in partners(40)]
    assert all(m.is_volume and m.body_count==1 for m in ring)
    assert sum(m.volume for m in ring)+mast.volume/39.6==pytest.approx(2*np.sqrt(2)*1.7**2)


def test_valleys():
    for n in range(-3,3):
        for x in range(-18,18):
            a = sail(n,x,x+1,.95,1,0,.12).vertices[1::2]
            b = sail(n+1,x,x+1,-1,-.95,0,.12).vertices[::2]
            np.testing.assert_allclose(a,b+[0,0,14])


def test_cathedral():
    c = Counter(role for role,_ in builder('neringa')())
    assert c['mast']==7 and c['partner']==14 and c['dog']==c['wedge']==28
    assert c['bench']==336 and c['rib']==6048 and c['keel']==420
