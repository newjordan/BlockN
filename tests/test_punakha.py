from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.punakha import bank_course, LANES
from core.architecture.timber_monuments import builder


def fits(parts):
    # Independent solid-angle occupancy on both sides of the lap and drift walls.
    p = np.array(list(product([-.37,-.31,-.12,-.06,.06,.12,.31,.37],
                              [-.03,.03,.37,.43,.77,.83],
                              [-.39,-.33,-.12,-.06,.06,.12,.33,.39])))
    x,y,z = p.T
    bore = (abs(x)<.09)&(abs(z)<.09)
    beam = (abs(x)<.34)&((y<.4)|(abs(z)>.36))
    bar = (abs(z)<.36)&(y>.4)
    p[:,2] -= 7
    for m,mask in zip(parts,[beam&~bore,bar&~bore,bore]):
        d = m.triangles[None]-p[:,None,None,:]
        a,b,c = (d/np.linalg.norm(d,axis=-1,keepdims=True)).transpose(2,0,1,3)
        inside = abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
        if not np.array_equal(inside,mask&(y>0)&(y<.8)):
            return False
    return True


@pytest.fixture(scope='module')
def joint():
    stock = list(bank_course(0))
    parts = [stock[i][1] for i in (4,9,14)]
    assert [m.euler_number for m in parts]==[-2,-16,2]
    assert fits(parts)
    return parts


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(3))
def test_damage(joint,axis,index):
    parts = joint.copy()
    parts[index] = parts[index].copy().apply_translation(.06*axis)
    assert not fits(parts)


def test_bearings():
    counts = Counter()
    tails,spans = {},{}
    for role,m in builder('punakha')():
        counts[role] += 1
        if role=='tail':
            x,y,z = m.bounds.mean(0)
            tails[round(x),np.sign(z),round(y/.8+.5)] = m.bounds
        if role=='girder' and m.extents[2]>30:
            spans[round(m.bounds.mean(0)[0])] = m.bounds
    for x,s in product(LANES,(-1,1)):
        upper = spans[x]
        for i in range(8):
            lower = tails[x,s,-i]
            assert lower[1,1]==pytest.approx(upper[0,1])
            assert min(lower[1,2],upper[1,2])-max(lower[0,2],upper[0,2])==pytest.approx(1.8 if not i else 9+1.85*(8-i))
            upper = lower
    assert counts['tail']==144 and counts['deadman']==32 and counts['drift']==288
    assert counts['blue']+counts['slate']==11520 and counts['girder']==27
