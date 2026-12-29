from collections import Counter
from itertools import product
from math import cos
import numpy as np
import pytest
from trimesh.transformations import rotation_matrix
from core.architecture.jinju_geommu import lap, members, TURN, Q, T
from core.architecture.timber_monuments import builder


def node(r):
    lower,pin = lap(r)
    upper = next(lap(r)).apply_transform(rotation_matrix(TURN,[0,1,0]))
    return lower,upper,pin


def check(r,parts):
    lower,upper,pin = parts
    for d,e in product((-.105,.105),repeat=2):
        for mesh,levels in ((lower,[0,.42]),(upper,[.42,.84]),(pin,[0,.84])):
            for y in levels:
                p = (r*T+Q*d-e,y,r+e)
                assert np.linalg.norm(mesh.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('k',range(9))
def test_closure(k):
    r = 11*cos(TURN/2)**k
    parts = node(r)
    check(r,parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = (2*r*T+2.52)*.72*.84
    assert parts[0].volume+parts[2].volume==pytest.approx(stock-Q*.72**2*.84)
    # Midpoint support under next ring's rotated vertex.
    s = r*cos(TURN/2)
    assert np.allclose(rotation_matrix(-TURN/2,[0,1,0])@[s*T,0,s,1],[0,0,r,1])


@pytest.mark.parametrize('i,d',list(product(range(3),range(3))))
def test_displaced(i,d):
    parts = node(11)
    parts[i].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(11,parts)


def test_loose_pin():
    with pytest.raises(AssertionError):
        check(11,(*node(11)[:2],list(lap(11,.09))[1]))


def test_courts():
    assert builder('jinju_geommu') is members
    c = Counter(r for r,_ in members())
    assert c['pine']+c['ochre']==c['pin']==264
    assert c['blade']==80 and c['seat']==1920 and c['kawara']==24192
