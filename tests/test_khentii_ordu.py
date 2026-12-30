from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture import khentii_ordu as camp
from core.architecture.timber_monuments import builder


def sample(w=.018):
    return [camp.diagonal(6,s,w) for s in (-1,1)]+[camp.pivot(w)]+[m for _,m in camp.socket()]


def check(m,*point):
    assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-8


def fit(parts,w):
    inner,outer,pin,ring,uni = parts
    for x,y in ((1,0),(-1,0),(0,1),(0,-1)):
        xy = np.array([x,y])*w*np.sqrt(2)
        for lath in (inner,outer):
            check(lath,*xy,10.045)
        for z in (9.98,10.11):
            check(pin,*xy,z)
    for x,h in product((-.053,.053),(.03,.13)):
        for m in (ring,uni):
            check(m,x,camp.roof(2.85)+h,2.85)


@pytest.mark.parametrize('w',[.012,.018,.024])
def test_punch(w):
    parts = sample(w)
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[-10,-10,2,0,2]
    assert parts[2].volume==pytest.approx(4*w*w*.13)


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_slip(i,k):
    parts = sample()
    parts[i].apply_translation(.032*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.018)


@pytest.mark.parametrize('w',[.04,.053,.065])
def test_crown(w):
    segments = []
    for t in (-2*camp.T/3,0,2*camp.T/3):
        ring,uni = [m for _,m in camp.socket(t,w)]
        assert ring.volume==pytest.approx(.45*(5.25*camp.T/3*.4-.2*w))
        assert uni.volume==pytest.approx(.51*.2*w+7.39*.168*.16)
        segments.append(set(map(tuple,ring.vertices.round(8))))
    assert len(segments[0]&segments[1])==len(segments[1]&segments[2])==8


def test_court():
    assert builder('khentii_ordu') is camp.members
    counts = Counter(role for role,m in camp.members())
    assert counts['hide']==4140 and counts['toono']==counts['uni']==360
    assert counts['willow']==counts['birch']==1265
    holes = Counter()
    for role,m in camp.khana():
        if role!='hide':
            holes.update(map(tuple,m.vertices[np.isclose(m.vertices[:,2],10.045)].round(7)))
    for role,m in camp.khana():
        if role=='hide':
            for x,y,z in m.vertices:
                assert holes[tuple(np.round([x,y,10.045],7))]==2
