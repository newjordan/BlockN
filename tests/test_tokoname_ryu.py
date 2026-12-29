from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.tokoname_ryu import trunnion, lantern, members
from core.architecture.timber_monuments import builder


def fit(parts):
    eye,journal,end,key = parts
    for m,r in ((eye,.57),(journal,.31)):
        np.testing.assert_allclose(m.bounds,[[4,-r,-r],[5,r,r]],atol=1e-9)
    for m,h in ((end,.22),(key,.74)):
        for y,z in product((-h,h),(-.09,.09)):
            for x in (5.05,5.27+.13*y):
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('i,axis',list(product(range(4),range(3))))
def test_drift(i,axis):
    parts = [m for _,m in trunnion()]
    fit(parts)
    parts[i].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock_and_reversed_key():
    parts = [m for _,m in trunnion()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts[2:])==pytest.approx(.65*.44**2+1.04*.22*.18)
    v = parts[-1].vertices
    v[:,1] *= -1
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('angle',np.linspace(0,np.pi/3,21))
def test_sweep(angle):
    for role,m in lantern(angle):
        x,y,z = m.vertices.T
        if role=='eye':
            assert np.hypot(y,z).min()*np.cos(np.pi/32)>.31
        if role=='journal':
            assert np.hypot(y,z).max()==pytest.approx(.31)
        if role in ('rib','louvre'):
            assert abs(x).max()<4
            assert np.max(y+.89*abs(x))<9
            if role=='louvre':
                assert abs(m.centroid[1])==pytest.approx(abs(m.centroid[2])*np.tan(angle))


def test_procession():
    assert builder('tokoname_ryu') is members
    c = Counter(r for r,_ in members())
    assert c['journal']==c['eye']==c['cotter']==60
    assert c['pillar']==600 and c['jar']==1350 and c['louvre']==840
