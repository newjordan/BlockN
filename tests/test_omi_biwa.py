from collections import Counter
import numpy as np
import pytest
from core.architecture.omi_biwa import SPAN, crossing, knuckle, court
from core.architecture.timber_monuments import builder


def fitted(parts):
    for m,r,lo,hi in zip(parts,[.118,.12,.118,.12,.118],
                         [-.52,-.41,-.52,.01,.42],[.52,-.01,-.42,.41,.52]):
        x,y,z = m.vertices.T
        ring = np.isclose(np.hypot(x,y),r,atol=1e-8)
        if ring.sum()!=64 or not np.allclose(m.bounds[:,2],[lo,hi]):
            return False
    return True


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(index,shift):
    parts = [m for _,m in knuckle(.12)]
    assert fitted(parts)
    parts[index].apply_translation(shift)
    assert not fitted(parts)


def test_pitch():
    for a in np.linspace(-.25,.25,41):
        stock = list(crossing(a))
        assert fitted([m.copy().apply_translation([0,0,1.5]) for _,m in stock[:5]])
        leaves = [m for role,m in stock if role=='leaf']
        for i,b in enumerate(m for role,m in stock if role=='stringer'):
            assert b.volume==pytest.approx((SPAN-1.6)*.44*.4)
            for leaf in leaves[2*i:2*i+2]:
                distances = np.linalg.norm(b.vertices[:,None]-leaf.vertices,axis=2)
                assert (distances<1e-7).sum()==4
    with pytest.raises(ValueError):
        list(knuckle(.26))


def test_raft():
    stock = list(court(1))
    for role,upper,lower in [('hull',-.5,-2.8),('sill',-.2,-.5),('board',0,-.2)]:
        assert all(np.allclose(m.bounds[:,1],[lower,upper]) for r,m in stock if r==role)
    assert sum(m.volume for r,m in stock if r=='board')==pytest.approx(.2*(34*54-14*18))


def test_palace():
    counts = Counter(r for r,m in builder('omi_biwa')())
    assert counts['hull']==132
    assert counts['pin']==counts['shore']==counts['leaf']==16
    assert counts['ridge']==6 and counts['deck']==8
    assert counts['kawara']>15000
