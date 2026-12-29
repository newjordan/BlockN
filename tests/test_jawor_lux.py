from collections import Counter
import numpy as np
import pytest
from core.architecture.jawor_lux import hanger
from core.architecture.timber_monuments import builder


def fit(parts):
    tie,post,*keys = [set(map(tuple,m.vertices.round(6))) for _,m in parts]
    assert len(tie&post)>=24
    for k in keys:
        assert len(k&post)==8 and len(k&tie)==8
        assert len(k&tie&post)==4


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('piece',range(4))
def test_damage(axis,piece):
    parts = list(hanger())
    fit(parts)
    parts[piece][1].apply_translation(.06*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = list(hanger())
    assert all(m.is_volume for _,m in parts)
    expected = 24.8*.7+.9*(33.55-19)+.68*.6*(18.3-17.62)+2*.18*.3
    assert sum(m.volume for _,m in parts)==pytest.approx(expected)


def test_nave():
    c = Counter(r for r,_ in builder('jawor_lux')())
    assert c['tie']==c['pendant']==13 and c['cotter']==26
    assert c['wax']==240 and c['tower']==26 and c['seat']==238
