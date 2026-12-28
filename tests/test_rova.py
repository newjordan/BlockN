from collections import Counter
import numpy as np
import pytest
from core.architecture.rova import carrier
from core.architecture.timber_monuments import builder


def fit(parts):
    jamb,beam,key = parts
    for s in (-1,1):
        for y in (5.36,5.76):
            for z in (-.4,.4):
                for m in (jamb,beam):
                    if not np.isclose(m.vertices,[s*.15,y,z]).all(1).any():
                        return False
            for z in (-.4,-.58-.18*(y-5.36)):
                if not np.isclose(beam.vertices,[s*.08,y,z]).all(1).any():
                    return False
        for y in (5.04,5.98):
            for z in (-.4,-.58-.18*(y-5.36)):
                if not np.isclose(key.vertices,[s*.08,y,z]).all(1).any():
                    return False
    return True


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(3))
def test_damage(axis,index):
    parts = [m for _,m in carrier()]
    assert fit(parts) and all(m.is_volume for m in parts)
    parts[index].apply_translation(.03*axis)
    assert not fit(parts)


def test_palace():
    counts = Counter()
    for role,m in builder('rova')():
        counts[role] += 1
        if role=='mast':
            assert np.allclose(m.bounds[:,1],[.8,37])
        if role=='tread':
            assert np.isclose(m.bounds[1,1],.94+(counts[role]-1)/6)
    assert counts['jamb']==counts['tusk']==counts['carrier']==84
    assert counts['mast']==1 and counts['horn']==4 and counts['tread']==72
    assert counts['slate']+counts['shingle']==12800
