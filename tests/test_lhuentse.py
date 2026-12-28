from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.lhuentse import fork_tail, gallery, canopy
from core.architecture.timber_monuments import builder


def seated(parts):
    for m,points in zip(parts,[
        product((-.3,-.12,.12,.3),(1.5,1.64),(1.74,1.94)),
        product((-.4,.4),(.5,.66),(-.8,-.36)),
        product((-.4,.4),(1,1.16),(.5,.94)),
        product((-.5,.5),(1.5,1.64),(1.74,1.94))]):
        if not all(np.any(np.linalg.norm(m.vertices-p,axis=1)<1e-7) for p in points):
            return False
    return True


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(index,shift):
    parts = [m for _,m in fork_tail()]
    assert seated(parts)
    parts[index].apply_translation(shift)
    assert not seated(parts)


def test_fork():
    parts = [m for _,m in fork_tail()]
    assert all(m.is_volume for m in parts)
    # Three chamfered blanks plus proud horns and exposed parts of crossbar.
    assert sum(m.volume for m in parts)==pytest.approx(
        .8*.5*(4.2+5.2+6.2-3*.15)+.36*.48*.32+.64*.14*.2)
    parts[3].apply_scale([.9,1,1])
    assert not seated(parts)


def test_deck_and_curb():
    stock = list(gallery())
    deck = [m for r,m in stock if r=='board']
    for r,m in stock:
        if r=='beak':
            assert all(m.bounds[1,1]==b.bounds[0,1] for b in deck)
    for radius in (4,12):
        *tiles,curb = list(canopy(radius,0))
        assert max(m.bounds[1,1] for _,m in tiles)==pytest.approx(curb[1].bounds[0,1]+.13)


def test_monastery():
    counts = Counter(r for r,m in builder('lhuentse')())
    assert counts['wheel']==26*24
    assert counts['fork']==counts['beak']==counts['step']==counts['kusabi']==26*7
    assert counts['shake']==7*16*(12*11+4*3)
