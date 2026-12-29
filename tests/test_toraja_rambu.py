from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.toraja_rambu import cradle, members, hall, lift
from core.architecture.timber_monuments import builder


def fit(parts):
    for m,ends in zip(parts,[(-.4,0),(0,.4),(-.72,.72)],strict=True):
        for z,a,b in product(ends,(-1,1),(-1,1)):
            u,v = a*(.1+.04*z),b*.1
            assert np.linalg.norm(m.vertices-[u-v,u+v,z],axis=1).min()<1e-9


def test_stock():
    parts = [m for _,m in cradle()]
    fit(parts)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(2*((22.1)*.64*.8+.64*.04))


@pytest.mark.parametrize('i,d',list(product(range(3),range(3))))
def test_shift(i,d):
    parts = [m for _,m in cradle()]
    parts[i].apply_translation(.025*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts)


def test_reverse():
    parts = [m for _,m in cradle()]
    parts[-1].vertices[:,2] *= -1
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.fixture(scope='module')
def ridge():
    return [m for r,m in hall(32) if r=='ridge']


@pytest.mark.parametrize('i',range(32))
def test_seams(ridge,i):
    a,b = ridge[i:i+2]
    end = a.vertices[a.vertices[:,2]==a.bounds[1,2]]
    assert len(end)==4
    for p in end:
        assert np.linalg.norm(b.vertices-p,axis=1).min()<1e-8
    assert end[:,1].min()==pytest.approx(32.64+lift(-32+4*((i+1)//2)))


def test_court():
    assert builder('toraja_rambu') is members
    n = Counter(r for r,_ in members())
    assert n['pin']==n['sunset']==n['sunrise']==85
    assert n['ridge']==165 and n['pile']==170 and n['tread']==240
    assert n['rafter']==n['rattan']==10200
