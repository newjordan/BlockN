from collections import Counter, defaultdict
from itertools import product
import numpy as np
import pytest
from core.architecture import shiomi as s, timber_monuments


def stock(tide):
    pieces = defaultdict(list)
    for role,m in s.mooring(tide):
        pieces[role].append(m)
    return pieces


def check(p,tide):
    guide, = p['guide']
    pin, = p['drift']
    eye, = p['eye']
    left,right = p['fork']
    throat, = p['throat']
    for xyz in product(*pin.bounds[:,:2].T,guide.bounds[:,2]):
        assert np.linalg.norm(guide.vertices-xyz,axis=1).min()<1e-7
    assert pin.bounds[0,2]<eye.bounds[0,2] and pin.bounds[1,2]>eye.bounds[1,2]
    assert guide.bounds[0,1]<eye.bounds[0,1]<eye.bounds[1,1]<pin.bounds[0,1]
    for x,y,z in product(*[guide.bounds[:,0],eye.bounds[:,1],guide.bounds[:,2]]):
        corner = np.array([x,y,z])+np.sign([x,0,z])*.04
        assert np.linalg.norm(eye.vertices-corner,axis=1).min()<1e-7
    assert np.allclose([left.bounds[1,0],right.bounds[0,0]],eye.bounds[:,0])
    assert np.allclose(throat.bounds[:,0],eye.bounds[:,0])
    assert np.isclose(throat.bounds[0,2],eye.bounds[1,2])
    for m in (left,right,throat,eye):
        assert np.allclose(m.bounds[:,1],[tide+1.1,tide+1.7])
        if m is not eye:
            assert np.isclose(m.bounds[1,2],2)


@pytest.mark.parametrize('tide',[-1.5,-.75,0,.75,1.5])
def test_travel(tide):
    check(stock(tide),tide)
    front,rear = [m for r,m in s.gangway(tide) if r=='drum']
    assert np.allclose([front.bounds[0,1],rear.bounds[0,1]],[2+tide,2])
    assert front.bounds[1,2]<8
    assert np.isclose(np.linalg.norm(front.centroid-rear.centroid),11)


@pytest.mark.parametrize('fault',['missing','drift','eye','guide','fork','throat'])
def test_damage(fault):
    p = stock(.75)
    if fault=='missing':
        p['drift'].clear()
    else:
        p[fault][0].apply_translation([.2,0,.6])
    with pytest.raises((AssertionError,ValueError)):
        check(p,.75)


def test_castle():
    c = Counter(role for role,m in timber_monuments.builder('shiomi')())
    assert c['shinbashira']==4 and c['shachi']==28
    assert c['guide']==c['eye']==c['drift']==18
    assert c['bulkhead']==162 and c['raft']==648 and c['slat']==88
    assert sum(c.values())>30000
