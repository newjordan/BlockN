from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hida_furukawa import fork, LEVELS, members
from core.architecture.timber_monuments import builder


def seated(parts,h,draw):
    for i,x in enumerate((-2,2)):
        rack,tine,key = parts[3*i:3*i+3]
        assert np.allclose(tine.bounds,[[x-.22,h,-1],[x+.22,h+.6,7.4]])
        for a,z in product((x-.22,x+.22),(-.5,.5)):
            for y in (h-.24-.14*z,h+.6):
                assert np.linalg.norm(rack.vertices-[a,y,z],axis=1).min()<1e-8
        for a,z in product((x-.22,x+.22),(-.88,.88)):
            for y in (h-.24-.14*z,h):
                assert np.linalg.norm(key.vertices-[a,y,z+draw],axis=1).min()<1e-8
        # Difference of two linear ramps is constant throughout remaining overlap.
        if draw-.88<.5:
            bottom = key.vertices[key.vertices[:,1]<h]
            assert np.allclose(bottom[:,1]-(h-.24-.14*bottom[:,2]),.14*draw)
    assert np.allclose(parts[-1].bounds,[[-2.22,h,-1.4],[2.22,h+.6,-1]])


@pytest.mark.parametrize('stage,draw' ,list(product(range(5),np.linspace(0,1.6,9))))
def test_draw(stage,draw):
    parts = [m for _,m in fork(stage,draw)]
    seated(parts,LEVELS[stage],draw)
    assert all(m.is_volume for m in parts)
    stock = 2*(10.6-5*.84*.44+.44*(.6*8.4+.24*1.76))+4.44*.6*.4
    assert sum(m.volume for m in parts)==pytest.approx(stock)


@pytest.mark.parametrize('i,k' ,list(product(range(7),range(3))))
def test_damage(i,k):
    parts = [m for _,m in fork(3)]
    parts[i].apply_translation(.05*np.eye(3)[k])
    with pytest.raises(AssertionError):
        seated(parts,6.5,0)


def test_palace():
    assert builder('hida_furukawa') is members
    counts = Counter()
    runners = []
    for role,m in members():
        counts[role]+=1
        if role=='runner':
            runners.append(m.bounds)
        if role=='tine':
            top = m.bounds[1,1]
        if role=='runner':
            assert np.isclose(top,m.bounds[0,1])
    assert counts['rack']==counts['kusabi']==counts['tine']==len(runners)==56
    assert counts['heel']==28 and counts['ridge']==7
    assert counts['copper']==7168 and counts['kawara']==18480
