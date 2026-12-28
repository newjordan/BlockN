from collections import Counter
import numpy as np
import pytest
from core.architecture.paijanne import crossing
from core.architecture.timber_monuments import builder


def fit(parts):
    stock = {r:[m for role,m in parts if role==r] for r,_ in parts}
    for i,x in enumerate((-10,10)):
        for j,z in enumerate((-10,10)):
            lower,upper = stock['bearer'][j],stock['upper'][i]
            mast,pin = stock['mast'][2*i+j],stock['pin'][2*i+j]
            for s in (-1,1):
                for t in (-1,1):
                    for m in (mast,lower,upper):
                        assert np.linalg.norm(m.vertices-[x+s*.2,10.42,z+t*.2],axis=1).min()<1e-8
                    for h in (10.65,10.79):
                        for m in (mast,upper):
                            assert np.linalg.norm(m.vertices-[x+s*.2,h,z+t*.07],axis=1).min()<1e-8
            assert np.allclose(pin.bounds,[[x-.78,10.65,z-.07],[x+.78,10.79,z+.07]])


@pytest.mark.parametrize('index',range(12))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = list(crossing())
    fit(parts)
    parts[index][1].apply_translation(np.eye(3)[axis]*.05)
    with pytest.raises(AssertionError):
        fit(parts)


def test_union():
    parts = list(crossing())
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(40+88-4+4*.56*.14**2)


def test_church():
    c = Counter(r for r,_ in builder('paijanne')())
    assert c['pine']+c['tar']+c['slate']==46080
    assert c['rib']==5120 and c['groin']==112 and c['seat']==208
    assert c['pin']==c['mast']==c['keel']==4
