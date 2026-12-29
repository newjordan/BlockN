from collections import Counter
import numpy as np
import pytest
from core.architecture.batusangkar import crown, ridge, seat, STATIONS
from core.architecture.timber_monuments import builder


def fit(parts):
    fork,beam,*keys = [set(map(tuple,m.vertices.round(7))) for _,m in parts]
    assert len(fork & beam)==48
    for key in keys:
        assert len(fork & key)==16 and len(beam & key)==8
    assert not keys[0] & keys[1]


@pytest.mark.parametrize('piece',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(piece,axis):
    parts = list(crown())
    fit(parts)
    parts[piece][1].apply_translation(np.eye(3)[axis]*.05)
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = list(crown())
    assert all(m.is_volume for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(1.61*1.2+2*.58*.2**2)
    for s,(_,m) in zip((-1,1),parts[2:]):
        assert m.vertices[m.vertices[:,2]*s>0,1].max()==pytest.approx(.52+.89*.08)
    for x in STATIONS:
        assert np.allclose(ridge(x+np.linspace(-.5,.5,11)),seat(x))


def test_precinct():
    c = Counter(r for r,_ in builder('batusangkar')())
    assert c['crotch']==c['billet']==25 and c['drift']==50
    assert c['horn']==7 and c['fanpost']==150 and c['tip']==12
    assert c['tread']==50 and c['dais']==10 and c['mat']==448
