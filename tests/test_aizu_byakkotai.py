from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.aizu_byakkotai import rack, members, stand
from core.architecture.timber_monuments import builder


def check(parts,stop):
    post,arm,pin = parts
    h = 1+.55*stop
    for s,d,z in product((-1,1),(-.07,.07),(.12,.26)):
        for mesh,w in ((post,.1+.09*z/.38),(arm,.1+.09*z/.38),(pin,.56)):
            assert np.linalg.norm(mesh.vertices-(s*w,h+d,z),axis=1).min()<1e-9
    assert pin.volume==pytest.approx(1.12*.14**2)


@pytest.mark.parametrize('stop',range(5))
def test_station(stop):
    parts = list(dict(rack(stop)).values())
    check(parts,stop)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    post,arm,pin = parts
    # Restore the empty driftways and the unoccupied lengths of the groove.
    void = (4.5-.44)*.38*.29+4*(.84-.29)*.14**2
    gross = .84*.58*4.5+.2*(.44+.31*.17)+.28*.14**2
    assert post.volume+arm.volume+pin.volume+void==pytest.approx(gross)
    bow = [m for role,m in stand(stop) if role=='yumi']
    for x in (-.6,.6):
        assert min(np.linalg.norm(m.vertices-(x,1.22+.55*stop,-.76),axis=1).min() for m in bow)<1e-9


@pytest.mark.parametrize('i,d',list(product(range(3),repeat=2)))
def test_damage(i,d):
    parts = list(dict(rack(2)).values())
    parts[i].apply_translation(.03*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts,2)


def test_narrow_tail():
    with pytest.raises(AssertionError):
        check(list(dict(rack(0,.05)).values()),0)


def test_galleries():
    assert builder('aizu_byakkotai') is members
    counts = Counter(r for r,_ in members())
    assert counts['way']==counts['arm']==counts['pin']==276
    assert counts['string']==138 and counts['stake']==42
    assert counts['pillar']==147+7*13
