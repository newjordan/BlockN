from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.suwa_onbashira import heel, members
from core.architecture.timber_monuments import builder


def check(parts,h,s):
    for (_,m),ends in zip(parts,[(-1,-.55),(.55,1),(-.55,.55),(-1.4,1.4)],strict=True):
        for z,x in product(ends,(-.24,.24)):
            for y in (.76,1.15+.065*z):
                p = (s*(5-4*y/h)+x,y,z)
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('h,s',list(product(range(21,37,5),(-1,1))))
def test_heel(h,s):
    parts = list(heel(h,s))
    check(parts,h,s)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    volume = 4*1.6+1.36*1.1*(h-1.6)+.48*.39*.8
    assert sum(m.volume for _,m in parts)==pytest.approx(volume)
    leg = parts[2][1]
    assert np.allclose(leg.vertices[leg.vertices[:,1]==h].mean(0),[s,h,0])


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_shift(i,d):
    parts = list(heel(26,1))
    parts[i][1].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts,26,1)


def test_backwards():
    parts = list(heel(26,1))
    parts[-1] = list(heel(26,1,-.065))[-1]
    with pytest.raises(AssertionError):
        check(parts,26,1)


def test_palace():
    assert builder('suwa_onbashira') is members
    c = Counter(r for r,_ in members())
    assert c['socket']==84 and c['shear']==c['cotter']==42
    assert c['fir']==7 and c['shinbashira']==14 and c['kawara']==17248
    assert c['seat']==1380
