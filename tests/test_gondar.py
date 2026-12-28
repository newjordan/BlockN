from collections import Counter
import numpy as np
import pytest
from core.architecture.gondar import spoke
from core.architecture.timber_monuments import builder


def fits(hub,rib,key):
    def shared(a,b):
        return sum(np.isclose(a.vertices,p,atol=1e-6,rtol=0).all(1).any() for p in b.vertices)
    return shared(hub,rib)==20 and shared(rib,key)==8


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_displaced(index,axis):
    parts = [m for _,m in spoke()]
    assert fits(*parts)
    parts[index].apply_translation(.04*axis)
    assert not fits(*parts)


def test_umbrella():
    count = Counter()
    hubs = []
    for role,m in builder('gondar')():
        count[role] += 1
        if role=='hub':
            hubs.append(m)
        elif role=='principal':
            rib = m
        elif role=='wedge':
            assert fits(hubs[-1],rib,m)
    for a,b in zip(hubs,hubs[1:]+hubs[:1]):
        assert sum(np.isclose(a.vertices,p).all(1).any() for p in b.vertices)==12
    assert count['hub']==count['principal']==count['wedge']==8
    assert count['post']==48 and count['rafter']==200 and count['kawara']==11928
