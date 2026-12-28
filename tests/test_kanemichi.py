from collections import Counter, defaultdict
import numpy as np
import pytest
from core.architecture import kanemichi as k, timber_monuments


def stock(index):
    p = defaultdict(list)
    for role,m in k.haul(index):
        p[role].append(m)
    return p


def check(p):
    pin, = p['cotter']
    bar, = p['brake']
    fore,aft = p['strap']
    assert np.allclose([fore.bounds[1,2],aft.bounds[0,2]],bar.bounds[:,2])
    for leaf in (fore,bar,aft):
        for z in leaf.bounds[:,2]:
            assert pin.bounds[0,2]<z<pin.bounds[1,2]
            for x in pin.bounds[:,0]:
                for y in pin.bounds[:,1]:
                    assert np.linalg.norm(leaf.vertices-[x,y,z],axis=1).min()<1e-7
    for runner,track,rack in zip(p['runner'],p['track'],p['rack'],strict=True):
        assert np.isclose(runner.bounds[0,1],track.bounds[1,1])
        assert np.isclose(runner.centroid[0],track.centroid[0])
        assert np.isclose(runner.bounds[1,1],fore.bounds[1,1])
        assert np.isclose(runner.bounds[0,1],bar.bounds[1,1])
        assert any(np.allclose(m.bounds[:,0],rack.bounds[:,0]) and
                   np.isclose(m.bounds[1,2],bar.bounds[0,2]) and
                   m.bounds[1,1]>bar.bounds[0,1] and
                   np.all(abs(m.bounds[:,0])<bar.bounds[1,0]) for m in p['stop'])
    assert np.isclose(p['bronze'][0].bounds[0,1],p['raft'][0].bounds[1,1])


@pytest.mark.parametrize('index',[1,15,32,46])
def test_engaged(index):
    check(stock(index))


@pytest.mark.parametrize('fault',['missing','cotter','brake','strap','runner','stop','bronze'])
def test_damage(fault):
    p = stock(15)
    if fault=='missing':
        p['cotter'].clear()
    elif fault=='stop':
        p['stop'].pop(14)
    else:
        p[fault][0].apply_translation([0,.19,.5])
    with pytest.raises((AssertionError,ValueError)):
        check(p)


def test_precinct():
    c = Counter(r for r,m in timber_monuments.builder('kanemichi')())
    assert c['tread']==300 and c['silk']==312 and c['lotus']==36
    assert c['stop']==200 and c['bronze']==2 and c['chock']==16
    assert sum(c.values())>10000
