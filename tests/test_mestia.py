from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.mestia import corbel
from core.architecture.timber_monuments import builder


def seated(parts):
    heel,hook,key = [m for _,m in parts]
    for x,z in product(key.bounds[:,0],[-.21,.21]):
        for m,y in [(heel,key.bounds[0,1]),(hook,key.bounds[1,1])]:
            if not np.any(np.all(np.isclose(m.vertices,[x,y,z]),axis=1)):
                return False
    return np.allclose(key.bounds[:,2],[-.36,.36])


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)])*.025)
def test_damage(index,axis):
    parts = list(corbel())
    assert seated(parts)
    parts[index][1].apply_translation(axis)
    assert not seated(parts)


def test_interlock():
    parts = list(corbel())
    assert all(m.is_volume for _,m in parts)
    assert np.isclose(sum(m.volume for _,m in parts),(.86*4-.22)*.42+.3*.2*.3)
    for x,y in [(4.5,.64),(4.9,.64),(6.2,.22),(6.6,.22)]:
        for _,m in parts[:2]:
            assert np.any(np.all(np.isclose(m.vertices,[x,y,.21]),axis=1))


def test_court():
    counts = Counter(role for role,m in builder('mestia')())
    assert counts['gold']==9 and counts['beam']==16
    assert counts['heel']==counts['hook']==counts['spline']==62*16
    assert counts['tread']==62*25 and counts['landing']==62*16
    assert counts['ridge']+counts['kawara']==17280
