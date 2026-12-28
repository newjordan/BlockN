from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.fale import capital
from core.architecture.timber_monuments import builder


def registered(parts):
    # Traverse both eyes, shoulders and the empty clearances beside the bands.
    p = np.array(list(product([-.46,-.4,-.23,-.19,0,.19,.23,.4,.46],
        [4.66,4.7,4.78,4.98,5.02,5.56,5.6,5.67,5.75],[-.28,-.24,-.2,-.16,.16,.2,.24,.28])))
    x,y,z = abs(p).T
    band = (z>.18)&(z<.26)
    expected = ((x<.42)&(y<5.58))|((x<.21)&(y<5.65))|(
        band&(y>4.68)&(y<5.73))
    p = np.vstack((p,[[0,5.2,z] for z in (-.89,-.83,.83,.89)]))
    expected = np.r_[expected,False,True,True,False]
    count = np.zeros(len(p))
    for m in parts:
        d = m.triangles[None]-p[:,None,None,:]
        a,b,c = (d/np.linalg.norm(d,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.array_equal(count,expected)


@pytest.fixture(scope='module')
def joint():
    parts = [m for _,m in capital()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[-2,2,0,0]
    assert registered(parts)
    return parts


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(4))
def test_shift(joint,index,axis):
    parts = joint.copy()
    parts[index] = parts[index].copy().apply_translation(.06*axis)
    assert not registered(parts)


def test_closed_bundles():
    counts = Counter()
    rings = []
    for role,m in builder('fale')():
        counts[role] += 1
        if role=='bundle':
            rings.append(m.vertices)
    v = np.array(rings).reshape(72,45,8,3)
    np.testing.assert_allclose(v[:,:,1::2],np.roll(v,-1,axis=0)[:,:,::2],atol=1e-9)
    assert counts['fork']==72 and counts['sennit']==144 and counts['mast']==3
    assert counts['rib']==2232 and counts['palm']+counts['leaf']==13392
