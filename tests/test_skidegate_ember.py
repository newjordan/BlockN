from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.skidegate_ember import saddle, slope
from core.architecture.timber_monuments import builder


def fit(parts,d):
    for x,y,z in product((-.52,.52),(14.55,14.81),(-.14,.14)):
        for m in parts:
            assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for m in parts[:2]:
        for z in (-.75,.75):
            assert np.linalg.norm(m.vertices-[0,14-d,z],axis=1).min()<1e-8


@pytest.mark.parametrize('d',[.1,.28,.43])
def test_saddle(d):
    parts = [m for _,m in saddle(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = 1.7*1.5*(15.25-.45)+.75*1.04*1.5+4.5*1.04*2.5+.7*.26*.28
    assert sum(m.volume for m in parts)==pytest.approx(stock)


@pytest.mark.parametrize('i,a',list(product(range(3),range(3))))
def test_damage(i,a):
    parts = [m for _,m in saddle()]
    parts[i].apply_translation(.035*np.eye(3)[a])
    with pytest.raises(AssertionError):
        fit(parts,.28)


def test_splice_and_bearings():
    beam = list(saddle())[1][1]
    a = beam.vertices[beam.vertices[:,2]==3]
    b = beam.vertices[beam.vertices[:,2]==-3]+[0,0,6]
    assert len(a)==len(b)>3
    assert np.allclose(sorted(a.tolist()),sorted(b.tolist()))
    top = beam.vertices[beam.vertices[:,1]>15.5]
    assert len(top)>4 and np.allclose(top[:,1]+.5*top[:,0],16)
    for s in (-1,1):
        spar = slope(3*s,21*s,16,.6,0,.28)
        x,y,_ = spar.vertices.T
        assert min(y+.5*(abs(x)-4))==16


def test_hall():
    c = Counter(r for r,_ in builder('skidegate_ember')())
    assert c['fork']==c['spine']==c['pin']==22
    assert c['batten']==4752 and c['spar']==88 and c['bridge']==36
    assert c['shell']==90*38 and c['board']==2088
