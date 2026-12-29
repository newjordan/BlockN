from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.takayama_age import ladder, members
from core.architecture.timber_monuments import builder


def check(parts,h,y):
    rack,shoe,bolt,tusk,head = parts
    assert all(m.is_volume for m in parts)
    def corners(m,xs,ys,zs):
        points = set(map(tuple,m.vertices.round(7)))
        assert all(tuple(np.round(p,7)) in points for p in product(xs,ys,zs))
    corners(rack,[-.18,.18],[y-.14,y+.14],[-.36,.36])
    corners(shoe,[-.42,.42],[y-.52,y+.52],[-.36,.36])
    corners(shoe,[-.18,.18],[y-.14,y+.14],[-.66,-.36,.36,.66])
    corners(bolt,[-.18,.18],[y-.14,y+.14],[-1,.66])
    corners(bolt,[-.18,.18],[y-.06,y+.06],[-.8,-.66])
    corners(tusk,[-.38,.38],[y-.06,y+.06],[-.8,-.66])
    corners(head,[-.3,.3],[y-.24,y+.24],[.66,.83])
    assert rack.volume==pytest.approx(.84*.72*h-(h-1)*.36*.28*.72)
    assert shoe.volume==pytest.approx((1.4*1.32-.84*.72)*1.04-.36*.28*.6)
    assert bolt.volume==pytest.approx(.36*(.28*1.66-.12*.14))


@pytest.mark.parametrize('y',range(1,48))
def test_lock(y):
    check([m for _,m in ladder(48,y)],48,y)


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_shift(i,d):
    parts = [m for _,m in ladder(24,5)]
    parts[i].apply_translation(.03*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts,24,5)


def test_plugged_slot():
    parts = [m for _,m in ladder(24,5)]
    parts[0] = parts[0].convex_hull
    with pytest.raises(AssertionError):
        check(parts,24,5)


def test_palace():
    assert builder('takayama_age') is members
    n = Counter(r for r,_ in members())
    assert n['rack']==n['shoe']==n['bolt']==n['tusk']==14
    assert n['carrier']==7 and n['chochin']==1260 and n['hashira']==300
    assert n['kawara']>30000
