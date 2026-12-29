from collections import Counter
import numpy as np
import pytest
from core.architecture.yogya_kelir import crown
from core.architecture.timber_monuments import builder


def fit(parts):
    vertices = [set(map(tuple,m.vertices.round(6))) for _,m in parts]
    for n in range(4):
        neck,front,side = vertices[3*n:3*n+3]
        low,high = vertices[12+2*(n%2)],vertices[13+2*(n//2)]
        assert len(neck & low)==56 and len(neck & high)==48
        assert len(front & neck)==len(side & neck)==8
        assert len(front & low)==len(side & high)==16


@pytest.mark.parametrize('piece',range(16))
@pytest.mark.parametrize('axis',range(3))
def test_shift(piece,axis):
    parts = list(crown())
    fit(parts)
    parts[piece][1].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('pin',[.09,.16,.24])
def test_stock(pin):
    parts = list(crown(pin))
    fit(parts)
    assert all(m.is_volume for _,m in parts)
    expected = 4*.84**2 + 2*(18.4+14.4)*.84*.64 + 8*.52*pin**2
    assert sum(m.volume for _,m in parts)==pytest.approx(expected)


def test_pendopo():
    counts = Counter()
    heads = set()
    for role,m in builder('yogya_kelir')():
        counts[role]+=1
        if role=='saka':
            heads.add(tuple(m.bounds[1]))
        if role=='neck':
            heads.remove((m.bounds[1,0],m.bounds[0,1],m.bounds[1,2]))
    assert not heads
    assert counts['saka']==counts['side']==counts['front']==4
    assert counts['flower']==660 and counts['stick']==12 and counts['mat']==392
    assert counts['rafter']==16*(32+30+20+18+10+8)
