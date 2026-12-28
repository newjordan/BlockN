from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kaga import bearing
from core.architecture.timber_monuments import builder


def registered(parts):
    p = np.array(list(product([-.63,-.48,-.43,-.23,-.18,.18,.23,.43,.48,.63],
        [2.28,2.32,2.68,2.72,2.93,2.97,3.03,3.13,3.17,3.3,3.34],[-.23,-.12,-.08,.08,.12,.23])))
    x,y,z = abs(p).T
    expected = ((x<.45)&(y<3.32)&((x>.2)|(y<2.3)|((y>2.7)&(y<3.15))))|(
        (y>2.95)&(y<3.15)&(z<.1))
    expected &= ~((x<.2)&(y>2.95)&(z>.1))
    count = np.zeros(len(p))
    for m in parts:
        d = m.triangles[None]-p[:,None,None,:]
        a,b,c = (d/np.linalg.norm(d,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.array_equal(count,expected)


@pytest.fixture(scope='module')
def joint():
    parts = [m for _,m in bearing()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[-2,2,2,2]
    assert registered(parts)
    return parts


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(4))
def test_shift(joint,index,axis):
    parts = joint.copy()
    parts[index] = parts[index].copy().apply_translation(.06*axis)
    assert not registered(parts)


def test_hall():
    counts = Counter(role for role,m in builder('kaga')())
    assert counts['ridge']==3 and counts['kawara']==13392 and counts['king']==156
    assert counts['axle']==54 and counts['fork']==counts['lid']==108
    assert counts['silk']==4320 and counts['kusabi']==counts['draw']==108


def test_reel_sweep():
    from core.architecture.kaga import reel
    for angle in np.linspace(0,np.pi/4,33):
        for role,m in reel(angle):
            if role in ('silk','swift','spoke'):
                assert abs(m.vertices[:,2]).max()<1.75 and m.bounds[0,1]>0
            if role=='axle':
                np.testing.assert_allclose(m.bounds,[[-.2,2.3,-2.55],[.2,2.7,2.55]])
