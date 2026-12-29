from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.bhaktapur_rath import chassis, wheel, STATIONS
from core.architecture.timber_monuments import builder


def fits(parts):
    for i,j in product(range(2),repeat=2):
        rail,shaft,key = parts[i],parts[2+3*j],parts[3+3*j+i]
        s,z = 2*i-1,4*j-2
        for y,d in product([1.22,1.78],[-1,1]):
            for mesh in (rail,shaft):
                for x in (1.6,2.2):
                    assert np.linalg.norm(mesh.vertices-[s*x,y,z+d*.28],axis=1).min()<1e-9
            for x in (2.2,2.38):
                assert np.linalg.norm(shaft.vertices-[s*x,y,z+d*.13],axis=1).min()<1e-9
        assert np.allclose(key.bounds, np.sort([[2.2*s,1,z-.13],[2.38*s,2,z+.13]],axis=0))


@pytest.mark.parametrize('i,d',list(product(range(8),range(3))))
def test_displacement(i,d):
    parts = [m for _,m in chassis()]
    parts[i].apply_translation(np.eye(3)[d]*.04)
    with pytest.raises(AssertionError):
        fits(parts)


def test_joinery():
    parts = [m for _,m in chassis()]
    fits(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        2*(9*.6*1.2-2*.6*.56**2+3.2*.8**2+2*.56**2)+4*.18*.26*(1-.56))


def test_bearing():
    journal,cap,boss,rim,*spokes = [m for _,m in wheel()]
    assert rim.bounds[0,1]==pytest.approx(0)
    assert boss.bounds[:,0]==pytest.approx([2.63,3.27])
    assert journal.bounds[1,0]==pytest.approx(cap.bounds[0,0])
    radius = lambda m: np.linalg.norm(m.vertices[:,1:]-[1.5,0],axis=1)
    assert radius(boss).min()-radius(journal).max()==pytest.approx(.01)
    for spoke in spokes:
        assert .25<radius(spoke).min()<.5<1.25<radius(spoke).max()<1.5


def test_square():
    for x,z,k in STATIONS:
        assert z+4.05*k<43-24
    c = Counter(r for r,m in builder('bhaktapur_rath')())
    assert c['tusk']==c['felloe']==28 and c['spoke']==448
    assert c['axletree']==14 and c['mast']==7 and c['rib']==2688
