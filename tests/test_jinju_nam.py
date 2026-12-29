from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.jinju_nam import lock, tree
from core.architecture.timber_monuments import builder


def fit(parts,t):
    for i,(_,m) in enumerate(parts):
        for x,z in product((-t,t),repeat=2):
            for y in [(0,.4),(.4,.64),(0,.64)][i]:
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('span,t',[(1.07,.09),(1.8,.12),(2,.06)])
def test_lap(span,t):
    parts = list(lock(span,t))
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx((4*span-.54)*.54*.64)
    # Independent inventory of each mating terrace, excluding the pin.
    for i,(_,m) in enumerate(parts[:2]):
        for h,area in [(.24,.54*(.54-2*t)),(.4,2*t*(.54-2*t))]:
            mask = (m.triangles[:,:,1]==h).all(1)
            assert m.area_faces[mask].sum()==pytest.approx(area)
            assert np.all(m.face_normals[mask,1]*(-1)**i>.99)


@pytest.mark.parametrize('i,d',list(product(range(3),range(3))))
def test_damage(i,d):
    parts = list(lock())
    parts[i][1].apply_translation(.05*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.09)


def test_tree():
    parts = list(tree())
    for i in range(4,20,4):
        shoe = parts[i][1].bounds
        base = parts[1 if i<=8 else 2][1].bounds
        assert shoe[0,1]==base[1,1]
        assert np.all(np.minimum(shoe[1],base[1])[[0,2]]-np.maximum(shoe[0],base[0])[[0,2]]>=.54)


def test_beacon():
    c = Counter(r for r,m in builder('jinju_nam')())
    assert c['shoe']==5*(77+45+21)
    assert c['raft']==828 and c['cord']==150
    assert c['kawara']>10000
