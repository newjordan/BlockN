from collections import Counter
import numpy as np
import pytest
from core.architecture.suncheon_beom import gongpo
from core.architecture.timber_monuments import builder


def fit(parts):
    a,b,c = [set(map(tuple,m.vertices.round(7))) for _,m in parts]
    assert len(a&b)==32
    assert len(a&c)==len(b&c)==8
    assert len(a&b&c)==4


@pytest.mark.parametrize('piece',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(piece,axis):
    parts = list(gongpo())
    fit(parts)
    parts[piece][1].apply_translation(.07*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('draft',[.01,.025,.05])
def test_housing(draft):
    parts = list(gongpo(draft))
    fit(parts)
    assert all(m.is_volume for _,m in parts)
    a,b = .18+2*draft,.18+2*draft*.86/.68
    assert sum(m.volume for _,m in parts)==pytest.approx(
        (2*3.88-.56)*.56*.68+.18*(a*a+a*b+b*b)/3)


def test_terraces():
    counts = Counter()
    heads = set()
    for role,m in builder('suncheon_beom')():
        counts[role]+=1
        if role=='pine':
            heads.add(tuple(np.round(m.bounds.mean(0)[[0,2]],5))+(round(m.bounds[1,1]+.44,5),))
        if role=='swallow':
            heads.remove(tuple(np.round(m.bounds.mean(0)[[0,2]],5))+(round(m.bounds[0,1],5),))
    assert not heads
    assert counts['drift']==counts['lotus']==counts['pine']==106
    assert counts['desk']==156 and counts['approach']==50
    assert counts['cap']==counts['kawara']==(4*(144-49+100-25+64+2*15*9+31*9))*4
