from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hardanger_isring import bearing, frame, roof, turn
from core.architecture.timber_monuments import builder


def fit(parts,d):
    mast,ring,key = parts
    for m,r in [(mast,.4),(ring,.85)]:
        for x,z in product([-r,r],[-.14,.14]):
            for y in (13.28,13.52+d*x):
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-7
    for x,y,z in key.vertices:
        assert abs(x)==pytest.approx(1.15)
        assert abs(z)==pytest.approx(.14)
        assert y==pytest.approx(13.28 if y<13.35 else 13.52+d*x)


@pytest.mark.parametrize('d',[.02,.05,.1])
def test_bearing(d):
    parts = [m for _,m in bearing(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(13.5*1.7**2+.6*.24*.28)


@pytest.mark.parametrize('part,axis',list(product(range(3),repeat=2)))
def test_damage(part,axis):
    parts = [m for _,m in bearing()]
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.05)


def test_toes_and_heads():
    for m in [m for role,m in frame() if role=='scissor']:
        x,y,z = m.vertices.T
        assert sum(y==14)==4
        assert np.allclose((y+abs(z-38))[y>20],25.95)


def test_seams():
    tiles = [m for role,m in roof(1) if role in ('slate','blue','sea','snow')]
    for a,b in zip(tiles[7::8],tiles[::8]):
        delta = a.vertices[:,None]-turn(b,1).vertices
        assert (np.linalg.norm(delta,axis=2)<1e-7).sum()==4


def test_arena():
    c = Counter(r for r,_ in builder('hardanger_isring')())
    assert c['key']==c['mast']==c['collar']==c['scissor']==96
    assert c['bench']==3888 and c['riser']==864
    assert sum(c[r] for r in ('slate','blue','sea','snow'))==29184
