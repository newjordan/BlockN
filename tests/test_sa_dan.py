from collections import Counter
import numpy as np
import pytest
from core.architecture.sa_dan import trestle, skin, level, BENTS
from core.architecture.timber_monuments import builder


def fit(parts):
    head,a,b,c,d = [set(map(tuple,m.vertices.round(7))) for _,m in parts]
    for blade,key in ((a,b),(c,d)):
        assert len(head & blade)==16
        assert len(head & key)==4 and len(blade & key)==8


@pytest.mark.parametrize('piece',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(piece,axis):
    parts = list(trestle())
    fit(parts)
    parts[piece][1].apply_translation(np.eye(3)[axis]*.07)
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = list(trestle())
    assert all(m.is_volume for _,m in parts)
    # Mortises cancel tenons; only exposed tusk ends add stock.
    excess = .18*(.27*(.2-.0385)+.39*(.2+.0445))
    stock = 3.3*.6*1.36+2*(6*.74*.44+.5*.5*.44+excess)
    assert sum(m.volume for _,m in parts)==pytest.approx(stock)
    for z in BENTS:
        assert np.allclose(skin(0,z+np.linspace(-.68,.68,31))-1.3,level(z)+.6)


def test_fan():
    c = Counter(r for r,_ in builder('sa_dan')())
    assert c['head']==49 and c['blade']==c['tusk']==98
    assert c['mat']==2352 and c['ridge']==105
    assert c['rush']+c['bamboo']==10080
