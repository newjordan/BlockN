from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.aomori_nebuta import spine, members, LEVELS
from core.architecture.timber_monuments import builder


def inspect(parts):
    def corner(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for n,h in enumerate(LEVELS):
        arm,left,right = parts[2+3*n:5+3*n]
        for s,key in ((-1,left),(1,right)):
            for d,half in ((-1,parts[0]),(1,parts[1])):
                for a in (-1,1):
                    for m in (half,arm):
                        corner(m,[s*.5,h+a*.35,d*.26])
                    for z in (d*.26,d*.8):
                        m = arm if abs(z)<.3 else key
                        for x in (.5,.75+.12*z):
                            corner(m,[s*x,h+a*.16,z])


@pytest.mark.parametrize('index,axis',list(product(range(14),range(3))))
def test_displaced(index,axis):
    parts = [m for _,m in spine()]
    inspect(parts)
    parts[index].apply_translation(np.eye(3)[axis]*.08)
    with pytest.raises(AssertionError):
        inspect(parts)


def test_stock_and_taper():
    parts = [m for _,m in spine()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(13*1.16+4*5*.7*.52+8*.25*.32*1.08)
    v = parts[3].vertices
    v[v[:,0]<-.51,0] = -.75
    with pytest.raises(AssertionError):
        inspect(parts)


def test_palace():
    assert builder('aomori_nebuta') is members
    c = Counter(r for r,_ in members())
    assert c['tusk']==40 and c['front']==c['back']==5
    assert c['seat']==2000 and c['post']==120 and c['kawara']==16640
