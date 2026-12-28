from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.castro import scarf, vault
from core.architecture.timber_monuments import builder


def seated(parts):
    p = np.array(list(product([x+d for x in (-1,-.69,-.47,.47,.69,1) for d in (-.02,.02)],
                              [14.02,14.58],[-.13,-.09,-.02,.02,.09,.13])))
    p = np.vstack((p, [[x,13.93,0] for x in (-.58,.58)]))
    count = np.zeros(len(p))
    for m in parts:
        d = m.triangles[None]-p[:,None,None,:]
        a,b,c = (d/np.linalg.norm(d,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.all(count==1)
@pytest.fixture(scope='module')
def joint():
    parts = [m for _,m in scarf()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert seated(parts)
    return parts


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(4))
def test_shift(joint,index,axis):
    parts = joint.copy()
    parts[index] = parts[index].copy().apply_translation(.12*axis)
    assert not seated(parts)


def test_hulls():
    # The two front vertices of every radial butt must meet the adjacent rib,
    # a crown timber, or a longitudinal plate at the spring line.
    ends = Counter()
    for role,m in vault(0):
        if role in ('drift','lining'):
            continue
        for x,y,z in m.vertices:
            if abs(z+.32)<1e-6 and (role=='rib' or role=='keel' or abs(x)==1.5):
                ends[round(x,6),round(y,6)] += 1
    for (x,y),n in ends.items():
        if y==9.5:
            assert min(abs(abs(x)-k) for k in (6.65,12))<=.76
            assert n==1
        else:
            assert n==2
    assert len(ends)==228


def test_shipwrights():
    counts = Counter(r for r,_ in builder('castro')())
    assert counts['rib']==1620 and counts['lining']==1554
    assert counts['port']==counts['starboard']==15 and counts['drift']==30
    assert counts['louvre']==192 and counts['glass']==28
    assert counts['slate']+counts['blue']==16792
