from collections import Counter
import numpy as np
import pytest
from core.architecture.kartli import crib, TURN, RATIO, rotate
from core.architecture.timber_monuments import builder


def seated(parts):
    for lower in parts[:2]:
        for upper in parts[2:]:
            a,b = [m.vertices[np.isclose(m.vertices[:,1],.5)] for m in (lower,upper)]
            if len(a)!=8 or len(b)!=8:
                return False
            if (np.linalg.norm(a[:,None]-b,axis=2).min(1)<1e-7).sum()!=4:
                return False
    return True


@pytest.mark.parametrize('i',range(4))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,axis):
    parts = [m for _,m in crib(9)]
    assert seated(parts)
    parts[i].apply_translation(axis*.04)
    assert not seated(parts)


@pytest.mark.parametrize('k',range(10))
def test_bearing(k):
    r = 9*RATIO**k
    parts = [m for _,m in crib(r)]
    assert seated(parts) and all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4*((2*r+1.34)*.6-.36))
    if k:
        for m in parts[:2]:
            v = rotate(m,TURN).vertices
            for sign in (-1,1):
                half = v[np.isclose(v[:,1],.5)]
                center = half[(half[:,0]*sign)>0].mean(0)
                assert max(abs(center[[0,2]]))==pytest.approx(r/RATIO)


def test_palace():
    c = Counter(r for r,_ in builder('kartli')())
    assert c['hearth']==5 and c['bed']==c['lock']==100
    assert c['mast']==120 and c['rib']==3400
    assert c['kawara']==280*sum(round(54*RATIO**k) for k in range(10))
