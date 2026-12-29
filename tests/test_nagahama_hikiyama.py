from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.nagahama_hikiyama import kingbox, race, members
from core.architecture.timber_monuments import builder


def fit(parts):
    box,heel,wedge,journal,hub = parts
    for m,w in [(box,.84),(heel,.36),(wedge,1.18)]:
        for x,z in product((-w,w),(-.12,.12)):
            for y in (.66,.9+.09*x):
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for m,r,y in [(journal,.32,1.12),(hub,.33,1.16)]:
        assert np.allclose(m.centroid[[0,2]],0)
        assert m.bounds[0,1]==pytest.approx(y)
        radii = np.linalg.norm(m.vertices[:,[0,2]],axis=1)
        assert (radii.max() if m is journal else radii.min())==pytest.approx(r)


@pytest.mark.parametrize('index,axis',list(product(range(5),range(3))))
def test_fault(index,axis):
    parts = [m for r,m in kingbox()]
    fit(parts)
    parts[index].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_solid_stock_and_taper():
    parts = [m for r,m in kingbox()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts[:3])==pytest.approx(1.68**2*1.12+.24**2*.68)
    v = parts[2].vertices
    v[v[:,1]>.7,1] = .9
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('t',[-.64,-.32,0,.32,.64])
def test_races(t):
    for r in (3,6):
        stock = list(race(r,t))
        for role,y in [('bed',.72),('shoe',1.32)]:
            ring = [m for k,m in stock if k==role]
            for a,b in zip(ring,ring[1:]+ring[:1]):
                assert np.isclose(a.vertices[:,1],y).sum()==4
                d = np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)
                assert (d<1e-8).sum()==4
        rollers = [m for k,m in stock if k=='roller']
        assert len(rollers)==24
        for i,m in enumerate(rollers):
            a = i*np.pi/12+t/2
            assert np.allclose(m.centroid,[r*np.cos(a),1.02,-r*np.sin(a)])
            assert np.allclose(m.bounds[:,1],[.72,1.32],atol=.0015)


def test_festival():
    assert builder('nagahama_hikiyama') is members
    counts = Counter(k for k,_ in members())
    assert counts['deck']==counts['wedge']==counts['ridge']==5
    assert counts['bed']==counts['shoe']==720 and counts['roller']==240
    assert counts['seat']==2000 and counts['lamp']==1920
