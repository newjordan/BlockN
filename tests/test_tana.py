from collections import Counter
from math import pi, cos, sin
import numpy as np
import pytest
from core.architecture.tana import BAYS, K, ceiling, scarf
from core.architecture.timber_monuments import builder


def fitted(parts):
    heel,toe,peg = [m.vertices for m in parts]
    def same(a,b):
        return np.allclose(a,b,atol=1e-9,rtol=0)
    if not same(heel[8:],toe[:8]):
        return False
    for lip in (heel[4:8],toe[12:]):
        if any(not np.any(np.linalg.norm(peg-v,axis=1)<1e-9) for v in lip):
            return False
    return same(toe[8:,1],ceiling(-toe[8:,2]))


@pytest.mark.parametrize('r',[7,13,19])
@pytest.mark.parametrize('i',range(3))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(r,i,d):
    parts = [m for _,m in scarf(r)]
    assert fitted(parts)
    parts[i].apply_translation(.02*d)
    assert not fitted(parts)


@pytest.mark.parametrize('r',[7,13,19])
def test_mitre_and_net_volume(r):
    heel,toe,peg = [m for _,m in scarf(r)]
    # Across each radial mitre, combined end faces must cover exactly the same strip.
    a = 2*pi/BAYS
    for layer in (0,1):
        v = (heel.vertices[:4],toe.vertices[8:12])[layer]
        adjacent = v[[1,2]] @ np.array([[cos(a),0,-sin(a)],[0,1,0],[sin(a),0,cos(a)]])
        np.testing.assert_allclose(adjacent,v[[0,3]],atol=1e-10)
    # Integrate 2K(r+t) * (1.04-.8t) for t in [-.3,.3].
    assert sum(m.volume for m in (heel,toe,peg))==pytest.approx(2*K*.6*(1.04*r-.8*.03))


def test_rotunda():
    counts = Counter(role for role,m in builder('tana')())
    assert counts['drift']==counts['post']==counts['capital']==72
    assert counts['rafter']==120 and counts['batten']==1080
    assert sum(counts[k] for k in ('straw','reed','honey'))==21600
    assert sum(counts.values())==25840
