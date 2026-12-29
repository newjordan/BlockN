from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.bregenz_welle import bogie, members, race, PITCH
from core.architecture.timber_monuments import builder


def fit(parts,z):
    blade,axle,*ends = parts
    for p in product((-.15,.15),(.48,.72),(z-.12,z+.12)):
        for m in (blade,axle):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s in (-1,1):
        for a,b,r in ((.15,.47,.1),(.15,.47,.4),(.47,.54,.17)):
            m = ends.pop(0)
            assert np.allclose(m.centroid,((a+b)*s/2,.6,z))
            assert np.isclose(m.extents[0],b-a)
            radii = np.linalg.norm(m.vertices[:,1:]-(.6,z),axis=1)
            assert np.isclose(radii.max(),r)
            if r==.4:
                assert np.isclose(radii.min(),.102)


@pytest.mark.parametrize('i,d',list(product(range(8),range(3))))
def test_damage(i,d):
    parts = [m for _,m in bogie(0,0)]
    fit(parts,0)
    parts[i].apply_translation(np.eye(3)[d]*.03)
    with pytest.raises(AssertionError):
        fit(parts,0)


@pytest.mark.parametrize('step',range(0,257,16))
def test_stroke(step):
    rail,left,right,*stock = [m for _,m in race(step)]
    assert rail.is_volume
    for i in range(7):
        parts = stock[i*8:i*8+8]
        fit(parts,1+2*i-step*PITCH)
        for m in parts:
            assert left.bounds[1,2]<m.bounds[0,2]<m.bounds[1,2]<right.bounds[0,2]
        for wheel in parts[3::3]:
            lo,hi = wheel.bounds[:,1]
            assert lo==pytest.approx(left.bounds[0,1]) and hi<1.04
            assert np.max(abs(wheel.vertices[:,0]))<.6
            assert np.max(abs(wheel.vertices[:,0]))>.2


def test_stock():
    with pytest.raises(ValueError):
        list(race(257))
    with pytest.raises(AssertionError):
        fit([m for _,m in bogie(0,0,.36)],0)
    blade,axle,*rest = [m for _,m in bogie(0,0)]
    assert blade.volume+axle.volume==pytest.approx(.3*1.12*.64)
    assert all(m.is_volume for m in (blade,axle,*rest))


def test_palace():
    assert builder('bregenz_welle') is members
    c = Counter(r for r,_ in members())
    assert c['race']==10 and c['wheel']==140 and c['blade']==70
    assert c['seat']==2400 and c['rib']==4800 and c['pipe']==310
