from collections import Counter
from itertools import product
import numpy as np
import pytest
from trimesh.transformations import rotation_matrix
from core.architecture.gdansk_bursztyn import PITCH, felloe, members, wheel
from core.architecture.timber_monuments import builder


def check(left,right,key):
    for m,ends in [(left,(0,.24)),(right,(-.24,0)),(key,(-.39,.39))]:
        assert m.is_volume
        for y,z,s in product((5.18,5.42),ends,(-1,1)):
            p = [s*(.11+.08*z),y,z]
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for m in (left,right):
        for y,x in product((5,5.6),(-.42,.42)):
            assert np.linalg.norm(m.vertices-[x,y,0],axis=1).min()<1e-8


def pair():
    m,k = dict(felloe()).values()
    return [m.copy().apply_transform(rotation_matrix(PITCH,[0,0,1])),m,k]


@pytest.mark.parametrize('i,d',list(product(range(3),range(3))))
def test_shift(i,d):
    parts = pair()
    parts[i].apply_translation(.025*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(*parts)


def test_reverse_draw():
    left,right,key = pair()
    with pytest.raises(AssertionError):
        check(left,right,dict(felloe(-.08))['wedge'])


@pytest.mark.parametrize('side,i',list(product((-1,1),range(16))))
def test_closed_ring(side,i):
    ring = [m for r,m in wheel() if r in ('felloe','wedge') and m.centroid[2]*side>0]
    angle = (i+.5*(side<0))*PITCH
    parts = [ring[(2*i+2)%32],ring[2*i],ring[2*i+1]]
    for m in parts:
        m.apply_translation([0,0,-side*1.6]).apply_transform(rotation_matrix(-angle,[0,0,1]))
    check(*parts)
    stock = (5.6**2-5**2)*np.tan(PITCH/2)*.48
    assert parts[1].volume+.22*.24*.48==pytest.approx(stock)


def test_bourse():
    assert builder('gdansk_bursztyn') is members
    n = Counter(r for r,_ in members())
    assert n['felloe']==n['wedge']==n['spoke']==160
    assert n['tread']==480 and n['drum']==5 and n['tile']==22400
