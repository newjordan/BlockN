from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.bothnia_risti import log, turn
from core.architecture.timber_monuments import builder


def corner(p):
    return [next(log(0,p=p))[1],next(turn(log(1,p=p),np.pi/2,-6,-6))[1]]


def fit(parts,p):
    for j,m in enumerate(parts):
        for x,z,y in product([-p,p],[-p,p],[j*.2,j*.2+.2]):
            assert np.linalg.norm(m.vertices-[x-6,y,z],axis=1).min()<1e-9


@pytest.mark.parametrize('i,d',list(product(range(2),range(3))))
def test_damage(i,d):
    parts = corner(.07)
    parts[i].apply_translation(np.eye(3)[d]*.03)
    with pytest.raises(AssertionError):
        fit(parts,.07)


@pytest.mark.parametrize('p',[.04,.07,.1])
def test_housing(p):
    parts = corner(p)
    fit(parts,p)
    for m in parts:
        assert m.is_volume and m.body_count==1
        assert m.volume==pytest.approx(13.32*.48*.4-2*.2*(.48**2+4*p*p))


def test_church():
    counts = Counter()
    pins = set()
    for role,m in builder('bothnia_risti')():
        counts[role]+=1
        if role=='drift':
            pins.add(tuple(np.round(m.bounds.mean(0),4)))
    assert len(pins)==counts['drift']==120
    assert counts['pew']==360 and counts['glass']==800 and counts['mast']==4
    assert sum(counts[r] for r in ('tar','slate','blue'))==4*(2*24*66+4*20*32+9*38)+8*47*14
