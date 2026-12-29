from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.roskilde_vaerft import crown, members, mould
from core.architecture.timber_monuments import builder


def fit(parts):
    keel = parts[0]
    assert np.allclose(keel.bounds,[[-1.5,0,-.65],[1.5,1.4,.65]])
    for s,arm,key in [(-1,*parts[1:3]),(1,*parts[3:])]:
        for x,y in ((.25,1),(.6,1),(.6,.32),(1.5,.32)):
            for z in (-.32,.32):
                for m in (arm,keel):
                    assert np.min(np.linalg.norm(m.vertices-[s*x,y,z],axis=1))<1e-7
        assert np.allclose(key.bounds[:,2],[-.96,.96])
        for m,d in ((arm,.32),(keel,.65),(key,.96)):
            for x,z in product((.8,1.04),(-d,d)):
                assert np.min(np.linalg.norm(m.vertices-[s*x,.82+s*.09*z,z],axis=1))<1e-7


def test_stock():
    parts = [m for _,m in crown()]
    fit(parts)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(3*1.4*1.3+4*.31*.24*.26)
    assert mould(24)==pytest.approx((12.5,-12.6))


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_shift(i,d):
    parts = [m for _,m in crown()]
    parts[i].apply_translation(np.eye(3)[d]*.02)
    with pytest.raises(AssertionError):
        fit(parts)


def test_wrong_hand():
    parts = [m for _,m in crown()]
    parts[2].vertices[:,2] *= -1
    with pytest.raises(AssertionError):
        fit(parts)


def test_fleet():
    assert builder('roskilde_vaerft') is members
    n = Counter(r for r,_ in members())
    assert n['keel']==103 and n['dog']==n['mast']==206
    assert n['rib']==4944 and n['frame']==181*24 and n['runner']==176
