from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.duyet import fork
from core.architecture.timber_monuments import builder


def seated(parts):
    p = np.array([(x,y,z) for x,z in product((-.37,-.35,-.15,-.13,.13,.15,.35,.37),
                                            (-.49,-.13,-.11,.11,.13,.49))
                  for y in (-.81,-.79,-.5,-.48,-.32+.09*x,-.3+.09*x,-.01)])
    count = np.zeros(len(p))
    for m in parts:
        d = m.triangles[None]-p[:,None,None,:]
        a,b,c = (d/np.linalg.norm(d,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.all(count==1)
@pytest.fixture(scope='module')
def joint():
    parts = [m for _,m in fork()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert seated(parts)
    return parts


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(4))
def test_shift(joint,index,axis):
    parts = joint.copy()
    parts[index] = parts[index].copy().apply_translation(.12*axis)
    assert not seated(parts)


def test_theatre():
    counts = Counter()
    bearings = set()
    for r,m in builder('duyet')():
        counts[r] += 1
        if r=='fork':
            x,y,z = m.bounds.mean(0)
            if y>4:
                assert (x,m.bounds[0,1],z) in bearings
            bearings.add((x,m.bounds[1,1],z))
        if r=='pillar' and m.bounds[0,1]==8:
            x,_,z = m.bounds.mean(0)
            bearings.remove((x,8,z))
    assert len(bearings)==26
    assert counts['fork']==counts['cotter']==52 and counts['arm']==104
    assert counts['seat']==144 and counts['principal']==26
    assert counts['kawara']==counts['roll']==7680
