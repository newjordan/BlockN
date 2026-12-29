from collections import Counter
from math import tan, pi
import numpy as np
import pytest
from core.architecture.gyeonghoeru import ring
from core.architecture.timber_monuments import builder


def fit(parts):
    v = [set(map(tuple,m.vertices.round(7))) for _,m in parts]
    for i in range(0,16,2):
        a,p,b = v[i],v[i+1],v[(i+2)%16]
        assert len(a & p)==12 and len(b & p)==12
        assert len(a & b & p)==6
        assert len(a & b)==28


@pytest.mark.parametrize('piece',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(piece,axis):
    parts = list(ring())
    fit(parts)
    parts[piece][1].apply_translation(np.eye(3)[axis]*.06)
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('r',[2.9,2.54,2.18])
def test_stock(r):
    parts = list(ring(r))
    fit(parts)
    assert all(m.is_volume for _,m in parts)
    area = 8*tan(pi/8)*(r**2-(r-.46)**2)
    assert sum(m.volume for _,m in parts)==pytest.approx(.3*area)


def test_island():
    c = Counter(r for r,_ in builder('gyeonghoeru')())
    assert c['pier']==c['pillar']==48 and c['pin']==840
    assert c['mat']==288 and c['kawara']==9504
