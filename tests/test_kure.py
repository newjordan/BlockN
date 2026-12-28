from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kure import tackle, bridge
from core.architecture.timber_monuments import builder


def registered(parts):
    p = np.array(list(product([.055,.095,.14,.18,.49,.53],
        [11.43,11.47,11.55,11.59,11.82,11.86,12.14,12.18,12.41,12.45],
        [s*z for s in (-1,1) for z in (.34,.6,.64,.76,.8,.92,.96)])))
    x,y,z = abs(p).T
    expected = ((z<.62)&(x<.51)&(y>11.45))|((z<.94)&(x<.16)&(abs(y-12)<.16))|(
        (z>.62)&(z<.78)&(x<.075)&(abs(y-12)<.43))
    count = np.zeros(len(p))
    for m in parts:
        d = m.triangles[None]-p[:,None,None,:]
        a,b,c = (d/np.linalg.norm(d,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.array_equal(count,expected)


@pytest.fixture(scope='module')
def joint():
    parts = [m for _,m in tackle()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[0,2,0,2,-2,0,0,0,0]
    assert registered(parts[:5])
    return parts[:5]


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(5))
def test_shift(joint,index,axis):
    parts = joint.copy()
    parts[index] = parts[index].copy().apply_translation(.06*axis)
    assert not registered(parts)


def test_arsenal():
    counts = Counter(role for role,m in builder('kure')())
    assert counts['ridge']==2 and counts['kawara']==17280 and counts['way']==64
    assert counts['roller']==counts['cotter']==24 and counts['sheave']==36
    assert counts['rib']==132 and counts['load']==6


def test_travel():
    wheels = [m for r,m in bridge() if r=='roller']
    assert len(wheels)==4
    for travel in np.linspace(-33,33,67):
        for m in wheels:
            assert m.bounds[0,1]==pytest.approx(14)
            assert abs(abs(m.vertices[:,0])-9).max()<.45
            assert abs(m.vertices[:,2]+travel).max()<35
