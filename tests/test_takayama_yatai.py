from collections import Counter
from math import pi, tan
import numpy as np
import pytest
from core.architecture.takayama_yatai import sector, wheel
from core.architecture.timber_monuments import builder


def seated(parts):
    for m,depth in zip(parts,[.18,.11,.24]):
        for z in (-depth,depth):
            for x in (-.055,.055):
                for y in (1.35,1.46+.16*z):
                    if not np.any(np.all(np.isclose(m.vertices,[x,y,z]),axis=1)):
                        return False
    return True


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)])*.02)
def test_damage(index,axis):
    parts = [m for _,m in sector()]
    assert seated(parts)
    parts[index].apply_translation(axis)
    assert not seated(parts)


def test_wheel():
    parts = [m for _,m in sector()]
    assert all(m.is_volume for m in parts)
    volume = tan(pi/12)*(1.6**2-1.22**2)*.36+.2*.22*.8+.11**2*.12
    assert np.isclose(sum(m.volume for m in parts),volume)
    rim,spoke,key = parts
    key.apply_transform(np.diag([-1,1,-1,1]))
    assert not seated(parts)
    assembled = list(wheel())
    for i in range(12):
        a,b = (assembled[1+3*j][1] for j in [i,(i+1)%12])
        shared = np.isclose(a.vertices[:,None,:],b.vertices).all(2)
        assert shared.sum()==16


def test_procession():
    counts = Counter(role for role,m in builder('takayama_yatai')())
    assert counts['hub']==72 and counts['axle']==36
    assert counts['drift']==counts['felloe']==counts['spoke']==864
    assert counts['board']==30*54+80*11
    assert counts['kawara']>12000
