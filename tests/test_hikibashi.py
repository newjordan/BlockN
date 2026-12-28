from collections import Counter, defaultdict
from itertools import product
import numpy as np
import pytest
from core.architecture import hikibashi as h, timber_monuments


def stock(index):
    p = defaultdict(list)
    for name,m in h.guide(index):
        p[name].append(m)
    return p


def check(p,index):
    pin, = p['lockbolt']
    beam, = p['runner']
    base, = p['sole']
    front,rear = p['jaw']
    assert beam.is_volume and beam.euler_number==-8
    assert np.allclose(beam.bounds[:,0],[3*index,24+3*index])
    assert np.allclose([front.bounds[1,2],rear.bounds[0,2]],beam.bounds[:,2])
    assert pin.bounds[0,2]<front.bounds[0,2]<rear.bounds[1,2]<pin.bounds[1,2]
    for m in (front,beam,rear):
        assert np.isclose(m.bounds[0,1],base.bounds[1,1])
        for corner in product(*pin.bounds[:,:2].T,m.bounds[:,2]):
            assert np.linalg.norm(m.vertices-corner,axis=1).min()<1e-7
    assert np.allclose(base.bounds[:,0],front.bounds[:,0])
    assert np.allclose(base.bounds[:,0],rear.bounds[:,0])


@pytest.mark.parametrize('index',range(5))
def test_telescoping(index):
    check(stock(index),index)
    ties = [m for role,m in h.place(h.leaf(),3*index,0) if role=='cross' and m.centroid[1]<2]
    assert len(ties)==9
    assert np.allclose([ties[0].bounds[0,0],ties[-1].bounds[1,0]],[3*index,24+3*index])
    assert all(np.isclose(m.bounds[0,1],.6) for m in ties)


@pytest.mark.parametrize('fault',['missing','withdrawn','runner','sole','jaw','lockbolt'])
def test_damage(fault):
    p = stock(2)
    if fault=='missing':
        p['lockbolt'].clear()
    elif fault=='withdrawn':
        p['lockbolt'][0].apply_translation([0,0,.5])
    else:
        p[fault][0].apply_translation([.25,0,0])
    with pytest.raises((AssertionError,ValueError)):
        check(p,2)


def test_precinct():
    counts = Counter(role for role,m in timber_monuments.builder('hikibashi')())
    assert counts['shinbashira']==4 and counts['shachi']==28
    assert counts['runner']==counts['lockbolt']==6 and counts['jaw']==12
    assert counts['web']==64 and counts['plank']==384 and counts['roofrib']==960
    assert sum(counts.values())>25000
