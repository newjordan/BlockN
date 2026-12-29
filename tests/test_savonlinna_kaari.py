from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.savonlinna_kaari import cradle, roof, N
from core.architecture.timber_monuments import builder


def fit(parts,t):
    for n,(_,m) in enumerate(parts):
        for i,(y,z) in enumerate(((.32,-.21),(.86,.21))):
            if n>=2 and i!=n-2:
                continue
            xs = [[-.55,-.29,.29,.55],[-.29,.29],[-.8,.8],[-.8,.8]][n]
            for p in product(xs,[y-t,y+t],[z-t,z+t]):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('t',[.07,.09,.13])
def test_stock(t):
    parts = list(cradle(t))
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    stock = (1.1+.52*1.18)*1.02+.58*1.64*4
    assert sum(m.volume for _,m in parts)==pytest.approx(stock+8*t*t*.5)


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = list(cradle())
    parts[i][1].apply_translation(np.eye(3)[d]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.09)


def points(m):
    return set(map(tuple,m.vertices.round(7)))


def test_lands():
    boards = [points(m) for role,m in roof(13) if role!='rib']
    for i,b in enumerate(boards):
        if i>=2*N:
            assert len(b & boards[i-2*N])==10
        if i//2%N:
            assert len(b & boards[i-2])==8


def test_harbour():
    c = Counter(r for r,m in builder('savonlinna_kaari')())
    assert c['fork']==c['keel']==c['king']==63 and c['drift']==126
    assert c['rib']==c['tar']+c['pine']+c['copper']==3024
    assert c['seat']==189 and c['pile']==428
