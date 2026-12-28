from collections import Counter
from math import pi
import numpy as np
import pytest
from core.architecture.urushi import tree
from core.architecture.timber_monuments import builder


@pytest.mark.parametrize('angle',[0,pi/8,pi/3])
def test_lock(angle):
    parts = list(tree(angle))
    bores = [m for r,m in parts if r in ('spindle','cheek','packing')]
    pins = [m for r,m in parts if r=='peg']
    axis = np.array([np.sin(angle),0,np.cos(angle)])
    transverse = np.array([[np.cos(angle),0,-np.sin(angle)],[0,1,0]])
    def engaged(pin,m):
        a,b = pin.vertices@axis,m.vertices@axis
        if not a.min()<b.min()<b.max()<a.max():
            return False
        hole = m.vertices@transverse.T
        return all(np.isclose(hole,p).all(1).any() for p in pin.vertices@transverse.T)
    def locked():
        return len(bores)==25 and all(sum(engaged(p,m) for p in pins)==1-m.euler_number//2 for m in bores)
    assert locked() and all(m.is_volume and m.euler_number in (0,-4) for m in bores)
    pins[1].apply_translation(axis*.2)
    assert not locked()
    pins[1].apply_translation(-axis*.2)
    pins.pop()
    assert not locked()


def test_seats():
    parts = list(tree(.23))
    def seated():
        return all(np.isclose(m.bounds[0,1],parts[i-1][1].bounds[1,1]) for i,(r,m) in enumerate(parts) if r=='tray')
    assert seated()
    next(m for r,m in parts if r=='tray').apply_translation([0,.05,0])
    assert not seated()


def test_palace():
    counts = Counter(r for r,m in builder('urushi')())
    assert counts['lacquer']==600 and counts['packing']==150 and counts.total()>15000
