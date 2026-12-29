from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.powys_awen import harp, N, sector
from core.architecture.timber_monuments import builder


def fit(parts,rake):
    assert len(parts)==4
    for i,(_,m) in enumerate(parts):
        for j,center in enumerate((12.36,13.04)):
            if i>=2 and i!=j+2:
                continue
            sections = [[-.6,-.26,.26,.6],[-.26,.26],[-.93,-.6,-.26,.26,.6,.93]]
            for x,d,z in product([24.89,25.11],[-.1,.1],sections[min(i,2)]):
                point = [x,center+d+(-1)**j*rake*z,z]
                assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-8


@pytest.mark.parametrize('rake',[0,.18,.3])
def test_harp(rake):
    parts = list(harp(rake))
    fit(parts,rake)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    stock = 7.8*1.4*1.2+.8*.52*(6.1-1.4)+2*.22*.2*.66
    assert sum(m.volume for _,m in parts)==pytest.approx(stock)


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = list(harp())
    parts[i][1].apply_translation(np.eye(3)[d]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.18)


def test_rotunda():
    c = Counter(role for role,_ in builder('powys_awen')())
    assert c['pillar']==c['hammer']==N==32
    assert c['string']==704 and c['pin']==64
    assert c['seat']==528 and c['approach']==288
    assert c['roof']==1856


def test_ring_closure():
    from trimesh.transformations import rotation_matrix
    m = sector(4.6,5.4,29,.6)
    points = lambda m: set(map(tuple,m.vertices.round(8)))
    a = points(m)
    for _ in range(N):
        prev = points(m)
        m.apply_transform(rotation_matrix(2*np.pi/N,[0,1,0]))
        assert len(prev & points(m))==4
    assert a==points(m)
