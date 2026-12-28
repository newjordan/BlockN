from collections import Counter
import numpy as np
import pytest
from core.architecture.yabusame import bent, STATIONS
from core.architecture.timber_monuments import builder


def engaged(rail,fork,key):
    def corner(m,p):
        return np.isclose(m.vertices,p).all(1).any()
    for x,y,z in key.vertices:
        inner = (np.sign(x)*.18,y,z)
        if not (corner(rail,inner) and corner(fork,inner) and corner(fork,(x,y,z))):
            return False
    return True


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('station',range(4))
def test_displaced(part,axis,station):
    pieces = list(bent())
    joint = [pieces[0][1],*[m for r,m in pieces[1+3*station:3+3*station]]]
    assert engaged(*joint)
    joint[part].apply_translation(.07*axis)
    assert not engaged(*joint)


def test_seating():
    pieces = list(bent())
    for j,z in enumerate(STATIONS):
        fork = pieces[1+3*j][1]
        assert fork.bounds[0,1]==pytest.approx(.4)
        assert fork.volume==pytest.approx(.76**2*(.6+.4*(z-8))+.4*(.76*.6-.16*.18))
    shoes = [m for r,m in pieces if r=='shoe']
    assert np.allclose([m.bounds[1,1] for m in shoes],2.08+.4*np.arange(14))
    counts = Counter(r for r,m in builder('yabusame')())
    assert counts['raker']==45 and counts['fork']==counts['lock']==180
    assert counts['kawara']==16560 and counts['bull']==6
    assert counts['mat']==924
