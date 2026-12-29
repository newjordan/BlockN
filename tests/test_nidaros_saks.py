from collections import Counter
import numpy as np
import pytest
from core.architecture.nidaros_saks import scissors, saddle
from core.architecture.timber_monuments import builder


def fit(parts):
    v = [set(map(tuple,m.vertices.round(7))) for _,m in parts]
    if len(v)==3:
        assert len(v[0]&v[1])==32
        assert len(v[0]&v[2])==len(v[1]&v[2])==8
    else:
        assert len(v[0]&v[1])==44
        for key in v[2:]:
            assert key <= v[0]&v[1]


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('joint,piece',[(scissors,i) for i in range(3)]+[(saddle,i) for i in range(4)])
def test_damage(axis,joint,piece):
    parts = list(joint())
    fit(parts)
    parts[piece][1].apply_translation(.09*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('size',[.03,.066,.09])
def test_cutting(size):
    for parts,stock in [(list(scissors(size*3)),(2*28*1.2-1.2**2)*.45+(6*size)**2*.35),
                        (list(saddle(size)),(2*9+3.4*2)*1.6)]:
        fit(parts)
        assert all(m.is_volume for _,m in parts)
        if parts[0][0]=="mast":
            x,y,_ = parts[0][1].vertices.T
            assert np.array_equal(np.unique(x[y==1]),np.unique(x[y==10]))
        assert sum(m.volume for _,m in parts)==pytest.approx(stock)


def test_longhall():
    c = Counter()
    feet = set()
    seats = set()
    for role,m in builder('nidaros_saks')():
        c[role]+=1
        if role in ('sun','moon','shoe'):
            p = m.vertices[np.isclose(m.vertices[:,1],12)]
            (seats if role=='shoe' else feet).add(tuple(p.mean(0).round(6)))
    assert feet==seats and len(feet)==42
    assert c['birch']==84 and c['drift']==21
    assert c['bench']==126 and c['rafter']==126
    assert c['tar']+c['umber']+c['kawara']==21*48*24 + 2*3*4*11*12
