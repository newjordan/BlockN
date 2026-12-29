from collections import Counter
import numpy as np
import pytest
from core.architecture.awa_shio import ring, W, TURN, helix
from core.architecture.timber_monuments import builder


def closure(beams):
    for a,b in zip(beams,beams[1:]+beams[:1]):
        shared = set(map(tuple,a.vertices.round(7))) & set(map(tuple,b.vertices.round(7)))
        assert Counter(y for _,y,_ in shared)=={-.8:4,-.4:4,0:4}


@pytest.mark.parametrize('index',range(12))
@pytest.mark.parametrize('axis',range(3))
def test_break_cycle(index,axis):
    beams = list(ring())
    closure(beams)
    beams[index].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        closure(beams)


def test_two_skew_rebates():
    for m in ring():
        assert m.is_volume
        assert m.volume==pytest.approx(.8*(7.5*2*W-(2*W)**2/np.sin(TURN)))


def test_tide_walk():
    prev = None
    for role,m in helix(6):
        if role!='walk':
            continue
        ends = set(map(tuple,m.vertices.round(7)))
        if prev:
            assert len(prev & ends)==4
        prev = ends
        high = m.bounds[1,1]
    assert high==pytest.approx(36.39)


def test_precinct():
    count = Counter(r for r,_ in builder('awa_shio')())
    assert count['chord']==count['lap']==90
    assert count['walk']==1440 and count['lamp']==288
    assert count['cap']+count['kawara']==40320
