from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.maramures_vortex import saddle, spiral, T
from core.architecture.timber_monuments import builder


def fit(parts):
    ring,post,key = (m for _,m in parts)
    def touch(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for x,s in product((6.22,6.78),(-1,1)):
        for y in (0,.7):
            for m in (ring,post):
                touch(m,[x,y,s*.42])
        for y in (.7,1+.14*(x-6.5)):
            touch(post,[x,y,s*.18])
    for x,s in product((5.65,7.35),(-1,1)):
        for y in (.7,1+.14*(x-6.5)):
            touch(key,[x,y,s*.18])


@pytest.mark.parametrize('index,axis',list(product(range(3),range(3))))
def test_damage(index,axis):
    parts = list(saddle())
    parts[index][1].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = list(saddle())
    fit(parts)
    assert all(m.is_volume for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(
        13*T*.7+1.3+.56*.84*.7+(1.7-.56)*.36*.3)


@pytest.mark.parametrize('n,hand',[(42,-1),(64,1)])
def test_rib(n,hand):
    ribs = [m for role,m in spiral(n,hand) if role=='rib']
    assert len(ribs)==n
    last = None
    for m in ribs:
        assert m.is_volume
        a,b = np.split(m.vertices[m.vertices[:,1].argsort()],2)
        if last is not None:
            assert np.linalg.norm(a[:,None]-last,axis=2).min(1).max()<1e-8
        last = b
    assert a is not None and last.mean(0)==pytest.approx([0,.55*n,hand*.036*6.5])


def test_ridge():
    c = Counter(role for role,_ in builder('maramures_vortex')())
    assert c['saddle']==c['shoulder']==c['tusk']==24
    assert c['rib']==c['batten']==1184 and c['bronze']==960 and c['pale']==552
