from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.nyatapola import tundal
from core.architecture.timber_monuments import builder


def fit(seat,shaft,lock):
    for p in product((-.13,.13),(-.4,0),(-.14,.14)):
        if not all(np.isclose(m.vertices,p).all(1).any() for m in (seat,shaft)):
            return False
    for m,w in ((seat,.38),(shaft,.13)):
        for p in product((-w,w),(-.25,-.15),(-.05,.05)):
            if not np.isclose(m.vertices,p).all(1).any():
                return False
    return np.allclose(lock.bounds,[[-.5,-.25,-.05],[.5,-.15,.05]])


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',np.eye(3))
def test_heel(part,axis):
    seat,shaft,lock = parts = [m for _,m in tundal()][:3]
    assert fit(*parts)
    assert seat.volume==pytest.approx(.76*.56*.91-.26*.4*.28-.5*.01)
    assert shaft.volume==pytest.approx(.48**2*2.6+.26*(.4*.28-.01))
    parts[part].apply_translation(axis*.04)
    assert not fit(*parts)


def test_eave_bearings():
    c = Counter()
    for role,m in builder('nyatapola')():
        c[role]+=1
        if role=='shaft':
            tip = m.vertices[np.isclose(m.vertices[:,1],m.bounds[1,1])]
            assert (tip[0,1]-14.1)/6==pytest.approx(round((tip[0,1]-14.1)/6))
            a = 11-2*round((tip[0,1]-14.1)/6)
            assert np.allclose(np.abs(tip[:,[0,2]].mean(0)).max(),a+2.4)
    assert c['seat']==c['shaft']==c['lock']==140
    assert c['kawara']==16*c['rafter']==19200
    assert c['tread']==50
