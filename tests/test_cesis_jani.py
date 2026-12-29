from collections import Counter
from itertools import product
import numpy as np
import pytest
from trimesh.transformations import rotation_matrix
from core.architecture.cesis_jani import STEP, T, saddle, braid, members
from core.architecture.timber_monuments import builder


def parts():
    return list(dict(saddle()).values())


def check(stock):
    sill,fork,lower,upper = stock
    for x,z,y in product((-.14,.14),(-.6,-.24,.24,.6),(.32,.6)):
        for mesh in (sill,fork):
            assert np.linalg.norm(mesh.vertices-(x,y,z),axis=1).min()<1e-9
    for x,z in product((-.14,.14),(-1.16,1.16)):
        for mesh in (lower,upper):
            assert np.linalg.norm(mesh.vertices-(x,.46+.072*z,z),axis=1).min()<1e-9


def test_stock():
    stock = parts()
    check(stock)
    assert all(m.is_volume and m.body_count==1 for m in stock)
    gross = 24*T*1.6*.9+1.6*.7+.72*.28*.28
    assert sum(m.volume for m in stock)==pytest.approx(gross)


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_drift(i,d):
    stock = parts()
    stock[i].apply_translation(.03*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(stock)


def test_wrong_hand():
    with pytest.raises(AssertionError):
        check(parts()[:3]+[dict(saddle(slope=-.072))['return']])


@pytest.mark.parametrize('side,i',list(product(range(24),range(3))))
def test_wreath_continuity(side,i):
    def segment(s,a,b):
        return braid(a,b,8*STEP*((i+s)%3),23).apply_transform(rotation_matrix(s*STEP,[0,1,0]))
    left = segment(side,7*STEP/16,STEP/2)
    right = segment(side+1,-STEP/2,-7*STEP/16)
    assert left.is_volume and right.is_volume
    assert np.allclose(left.vertices[4:],right.vertices[:4])


def test_palace():
    assert builder('cesis_jani') is members
    counts = Counter(r for r,_ in members())
    assert counts['plate']==counts['fork']==counts['draw']==counts['return']==120
    assert counts['bench']==2800 and counts['birch']==1440
