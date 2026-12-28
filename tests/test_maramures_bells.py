from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.maramures_bells import ring, T, A
from core.architecture.timber_monuments import builder


def seated(parts):
    # Each drift corner must project to a common lower and upper lap bore.
    rails = [m for role,m in parts if role!='drift']
    for role,m in parts:
        if role!='drift':
            continue
        if not np.allclose(m.bounds[:,1],[-.15,.99]):
            return False
        for x,y,z in m.vertices:
            if y>0:
                continue
            for h,n in [(0,1),(.4,2),(.8,1)]:
                if sum(np.any(np.all(np.isclose(r.vertices,[x,h,z]),axis=1)) for r in rails)!=n:
                    return False
    return True


@pytest.mark.parametrize('index',range(16))
@pytest.mark.parametrize('axis',np.eye(3)*.025)
def test_damage(index,axis):
    parts = list(ring())
    assert seated(parts)
    parts[index][1].apply_translation(axis)
    assert not seated(parts)


def test_closed_laps():
    parts = list(ring())
    assert all(m.is_volume for _,m in parts)
    overhang = 8*.34*.14*T*(3.51**2-3.29**2)/2
    assert np.isclose(sum(m.volume for _,m in parts),8*T*(3.8**2-3**2)*.8+overhang)
    # Project each rail onto its own face to check the full-depth middle web.
    for i,m in enumerate(m for role,m in parts if role!='drift'):
        x,y,z = m.vertices.T
        r = x*np.cos(i*A)+z*np.sin(i*A)
        s = (z*np.cos(i*A)-x*np.sin(i*A))/r/T
        for a,b,c in product([3,3.8],[0,.8],[-.5,.5] if i%2 else [-1,1]):
            assert np.any(np.isclose(r,a)&np.isclose(y,b)&np.isclose(s,c))


def test_citadel():
    counts = Counter(role for role,m in builder('maramures_bells')())
    assert counts['yoke']==counts['stem']==7 and counts['bronze']==1680
    assert counts['drift']==56 and counts['heel']==counts['caprail']==28
    assert counts['kawara']==28488 and counts['gold']==14
