from collections import Counter
import numpy as np
import pytest
from core.architecture.ria_vieira import heel
from core.architecture.timber_monuments import builder


def fit(parts):
    a,b,c = [set(map(tuple,m.vertices.round(7))) for _,m in parts]
    assert (len(a&b),len(a&c),len(b&c))==(80,24,16)


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('piece',range(3))
def test_damage(axis,piece):
    parts = list(heel())
    fit(parts)
    parts[piece][1].apply_translation(.09*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('draft',[.03,.07,.11])
def test_stock(draft):
    parts = list(heel(draft))
    fit(parts)
    assert all(m.is_volume for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(2*2*1.68+1.4*1.2+.8*.38*.46)


def test_hull():
    c = Counter()
    corners = Counter()
    for role,m in builder('ria_vieira')():
        c[role]+=1
        if role in ('trim','sea','slate','blue'):
            corners.update(map(tuple,m.vertices.round(6)))
    assert c['shoe']==c['fork']==c['drift']==82
    assert c['rib']==41*48 and c['keel']==82
    assert c['seat']==720
    assert Counter(corners.values())=={1:8,2:4*(47+409),4:2*47*409}
