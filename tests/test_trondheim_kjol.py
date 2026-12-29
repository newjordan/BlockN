from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.trondheim_kjol import futtocks, members, mould, strakes, STATIONS, bent, sheer
from core.architecture.timber_monuments import builder


def fit(parts):
    a,b,*pins = parts
    for x in (-.5,.5):
        for h,z in product((.32,.68),(-.4,.4)):
            for m in (a,b):
                assert np.linalg.norm(m.vertices-[x,mould(x)+h,z],axis=1).min()<1e-8
    for pin,u in zip(pins,(-1.25,1.25)):
        for x,z in product((u-.11,u+.11),(-.11,.11)):
            for m,heights in [(a,(0,.68)),(b,(.68,1)),(pin,(-.22,1.18))]:
                for h in heights:
                    assert np.linalg.norm(m.vertices-[x,mould(x)+h,z],axis=1).min()<1e-8


@pytest.mark.parametrize('index,axis',list(product(range(4),range(3))))
def test_shift(index,axis):
    parts = [m for _,m in futtocks()]
    fit(parts)
    parts[index].apply_translation(np.eye(3)[axis]*.05)
    with pytest.raises(AssertionError):
        fit(parts)


def test_hook_and_stock():
    parts = [m for _,m in futtocks()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(16*.8+2*.22**2*.4)
    v = parts[0].vertices
    v[(abs(v[:,0])==.5)&np.isclose(v[:,1]-mould(v[:,0]),.32),1] += .16
    with pytest.raises(AssertionError):
        fit(parts)


def test_rebates():
    stock = [m for _,m in strakes()]
    for side in (0,1):
        boards = stock[side::2]
        for a,b in zip(boards,boards[1:]):
            d = np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)
            assert (d<1e-8).sum()>=4
        assert sum(m.volume for m in boards)==pytest.approx((8+.04)*.22*3)


@pytest.mark.parametrize('d',STATIONS)
def test_bearings(d):
    parts = list(bent(d))
    for r,m in parts:
        if r in ('port','starboard'):
            assert m.bounds[0,1]==pytest.approx(13+sheer(d))
        if r=='tie':
            assert np.allclose(m.bounds[:,1],[12.4+sheer(d),13+sheer(d)])
        if r=='mast':
            assert m.bounds[1,1]==pytest.approx(12.4+sheer(d))


def test_cathedral():
    assert builder('trondheim_kjol') is members
    c = Counter(k for k,_ in members())
    assert c['port']==c['starboard']==105 and c['trenail']==210
    assert c['seat']==3136 and c['purlin']==1176 and c['mast']==224
