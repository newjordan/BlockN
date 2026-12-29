from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.toraja_rante import saddle, hall
from core.architecture.timber_monuments import builder


def fit(parts,d):
    def hit(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    base,left,right,key = parts
    for s,m in [(-1,left),(1,right)]:
        for x,b in product((.21*s,.65*s),(-1,1)):
            for member in (base,m):
                hit(member,(x,.36,b*.38))
                for y in (.49,.67):
                    p = x,y,b*(.11+d*x)
                    hit(member,p)
    for x,y,b in product((-.8,.8),(.49,.67),(-1,1)):
        for m in (base,key):
            hit(m,(x,y,b*(.11+d*x)))


@pytest.mark.parametrize('d',[0,.03,.06])
def test_stock(d):
    parts = [m for _,m in saddle(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.8*(1.6*.76+.88*.24))


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in saddle()]
    parts[i].apply_translation(.035*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.03)


def test_bearings():
    stock = list(hall())
    def bounds(role):
        return np.array([m.bounds for r,m in stock if r==role])
    np.testing.assert_allclose(bounds('mast')[:,1,1],bounds('saddle')[:,0,1])
    for side in (0,1):
        runners = bounds('runner')[side::2]
        for i,m in enumerate([m for r,m in stock if r=='splice'][side::2]):
            for k in (0,1):
                edge = m.vertices[m.vertices[:,2]==m.bounds[k,2]]
                np.testing.assert_allclose(np.ptp(edge,axis=0),[.44,.8,0])
                face = runners[i+k].copy()
                face[:,2] = face[1-k,2]
                np.testing.assert_allclose([edge.min(0),edge.max(0)],face)


def test_court():
    counts = Counter(r for r,m in builder('toraja_rante')())
    assert counts['saddle']==counts['drift']==63 and counts['runner']==126
    assert counts['splice']==108 and counts['rafter']==1008 and counts['horn']==540
