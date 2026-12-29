from collections import Counter
import numpy as np
import pytest
from core.architecture.kiso_taiko import root, wind, RISE, BAY
from core.architecture.timber_monuments import builder


def fit(parts):
    curb,blade,peg = parts
    for mesh in (curb,blade):
        for r,t in [(10,.8),(10.24,.8),(10.24,.48),(11,.48)]:
            for s in (-1,1):
                assert np.isclose(mesh.vertices,[r,-.46,s*t]).all(1).any()
    for r in (10.48,10.64):
        for t in (-.23,.23):
            for mesh,y in [(curb,-.78),(blade,0),(peg,0),(peg,-.87)]:
                assert np.isclose(mesh.vertices,[r,y,t]).all(1).any()


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in root()]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in root()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(2*(1.2*.78+4*.46)+.09*.16*.46)


@pytest.mark.parametrize('start',[0,1])
def test_continuous(start):
    blade = dict(root())['blade']
    last = None
    for i in range(384):
        m = wind(blade.copy(),i,start)
        if last is not None:
            assert len(set(map(tuple,last.vertices.round(7))) & set(map(tuple,m.vertices.round(7))))>=10
        last = m
    assert last.bounds[1,1]==pytest.approx(48)
    assert 48*RISE-1.22-1.76>3 and RISE/(11*BAY)<.18


def test_tower():
    c = Counter(r for r,_ in builder('kiso_taiko')())
    assert c['peg']==c['curb']==c['blade']==768
    assert c['skin']==216 and c['stave']==1728 and c['lamp']==192
    assert c['cap']+c['kawara']==29184
