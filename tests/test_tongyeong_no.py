from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.tongyeong_no import wings, roof, hull
from core.architecture.timber_monuments import builder


def seat(parts,w):
    for m,(lo,hi) in zip(parts,[(0,.36),(.36,.72),(-.38,0),(-.38,.72)]):
        for p in product((-w,w),(lo,hi),(-w,w)):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for p in product((-.32,.32),[.36],(-.32,.32)):
        for m in parts[:2]:
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('w',[.06,.1,.16])
def test_laps(w):
    parts = [m for _,m in wings(w)]
    seat(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    # Subtract four swept triangular tips and one overlap, no net drift loss.
    expected = 2*3.6*.72*.64-4*.8*.72*.64*.64/2-.64**2*.72+1.08**2*.38
    assert sum(m.volume for m in parts)==pytest.approx(expected)


@pytest.mark.parametrize('i,axis',list(product(range(4),range(3))))
def test_damage(i,axis):
    parts = [m for _,m in wings()]
    parts[i].apply_translation(.13*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        seat(parts,.1)


def test_mould_lines():
    strakes = np.array([m.vertices for r,m in hull() if r in ('oak','red')]).reshape(58,2,18,8,3)
    tiles = np.array([m.vertices for _,m in roof(8,46,True) if m.extents[0]==.5]).reshape(42,42,8,3)
    for grid,axes in [(strakes,(0,2)),(tiles,(0,1))]:
        for axis in axes:
            a = np.moveaxis(grid,axis,0)
            d = a[:-1,...,None,:]-a[1:,...,None,:,:]
            assert ((np.linalg.norm(d,axis=-1)<1e-8).sum(axis=(-2,-1))==4).all()


def test_slip():
    c = Counter(r for r,_ in builder('tongyeong_no')())
    assert c['drift']==c['abacus']==c['lintel']==112
    assert c['cradle']==29 and c['rib']==87+396
    assert c['joist']==84 and c['jack']==21
    assert c["core"]==155 and c["girder"]==21
