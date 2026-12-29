from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.chichibu_mawari import sector, spin, PITCH, members, bearing
from core.architecture.timber_monuments import builder


def seam(a,b,key):
    for side,m in ((-1,a),(1,b)):
        for r,t,s in product((3.4,4.6),(0,1),(-1,1)):
            angle = side*t*PITCH/3
            p = [r*np.cos(angle),s*(.216 if t else .09),r*np.sin(angle)]
            for stock in (key,m):
                assert np.linalg.norm(stock.vertices-p,axis=1).min()<1e-8


def joint():
    return [sector().apply_transform(spin(PITCH)),sector(),sector(True)]


def test_closure():
    parts = joint()
    seam(*parts)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts[1:])==pytest.approx(1.5*np.sin(PITCH/3)*(4.6**2-3.4**2)*.72)


@pytest.mark.parametrize('i,d',list(product(range(3),range(3))))
def test_damage(i,d):
    parts = joint()
    parts[i].apply_translation(np.eye(3)[d]*.03)
    with pytest.raises(AssertionError):
        seam(*parts)


def test_lost_flare():
    a,b,key = joint()
    key.vertices[:,1] = np.clip(key.vertices[:,1],-.09,.09)
    with pytest.raises(AssertionError):
        seam(a,b,key)


@pytest.mark.parametrize('angle',np.linspace(0,PITCH,17))
def test_slew(angle):
    parts = list(bearing(angle))
    for start,phase in [(2,0),(51,angle)]:
        hub = parts[start-1][1]
        radii = np.linalg.norm(hub.vertices[:,::2],axis=1)
        assert radii.min()*np.cos(np.pi/48)>.8
        for j in range(24):
            stocks = [parts[start+k][1] for k in ((j-1)%24,j,j+24)]
            for m in stocks[:2]:
                assert m.bounds[1 if start==2 else 0,1]==pytest.approx(3.72)
            seam(*(m.copy().apply_translation([0,-hub.centroid[1],0]).apply_transform(spin(phase+j*PITCH)) for m in stocks))


def test_palace():
    assert builder('chichibu_mawari') is members
    counts = Counter(r for r,_ in members())
    assert counts['race']==counts['runner']==168
    assert counts['butterfly']==336 and counts['wheel']==28
    assert counts['lacquer']==288 and counts['kawara']==17*1344+7*1680
