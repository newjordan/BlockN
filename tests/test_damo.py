from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.damo import belt
from core.architecture.timber_monuments import builder


def registered(parts):
    p = np.array(list(product([-.3,-.26,-.1,-.06,.06,.1,.26,.3],
        [-.02,.02,.28,.32,.58,.62],
        [-.62,-.58,-.5,-.46,-.34,-.3,-.22,-.18,.18,.22,.3,.34,.46,.5,.58,.62])))
    x,y,z = abs(p[:,0]),p[:,1],abs(p[:,2])
    expected = (y>0)&(y<.6)&((x<.28)|((z>.2)&(z<.6)))
    count = np.zeros(len(p))
    for m in parts:
        d = m.triangles[None]-p[:,None,None,:]
        a,b,c = (d/np.linalg.norm(d,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.array_equal(count,expected)


@pytest.fixture(scope='module')
def joint():
    parts = [m for _,m in belt()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[0,0,-2,2,2]
    assert registered(parts)
    return parts


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(5))
def test_shift(joint,index,axis):
    parts = joint.copy()
    parts[index] = parts[index].copy().apply_translation(.06*axis)
    assert not registered(parts)


def test_sanctuary():
    counts = Counter()
    seats = set()
    for role,m in builder('damo')():
        counts[role] += 1
        if role=='head':
            seats.add(tuple(m.bounds.mean(0).round(2)))
    assert len(seats)==counts['head']==332
    assert counts['runner']==counts['drift']==664
    assert counts['mast']==26 and counts['panel']==counts['boss']==56
    assert counts['rim']==counts['petal']*2==448
    for s,z,y in product((-1,1),range(-26,27,4),(10,12,14)):
        assert (8*s,y+.3,z) in seats
