from collections import Counter
import numpy as np
import pytest
from core.architecture.lofoten_ting import rib, panel, rotation, BAY
from core.architecture.timber_monuments import builder


def fit(parts):
    a,b,p,q = [set(map(tuple,m.vertices.round(7))) for _,m in parts]
    for pin in (p,q):
        assert len(pin&a)==len(pin&b)==8
        assert len(pin&a&b)==4


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('piece',range(4))
def test_damage(axis,piece):
    parts = list(rib())
    fit(parts)
    parts[piece][1].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_bilge():
    parts = list(rib())
    assert all(m.is_volume for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(18*.8*.64+2*.38*.18*.2)
    for i in range(72):
        a = 3+.25*i
        m = panel(a,a+.25,.8,.12,roof=True)
        n = m.copy().apply_transform(rotation(BAY))
        assert len(set(map(tuple,m.vertices.round(7))) & set(map(tuple,n.vertices.round(7))))==4


def test_assembly():
    c = Counter(r for r,_ in builder('lofoten_ting')())
    assert c['keel']==c['wale']==36 and c['trenail']==72
    assert c['seat']==300 and c['lath']==2592 and c['pad']==72 and c['lintel']==6
