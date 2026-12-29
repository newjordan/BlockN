from collections import Counter
from itertools import product
import numpy as np
import pytest
from trimesh.transformations import rotation_matrix
from core.architecture.andong_madang import truss, roof, STEP
from core.architecture.timber_monuments import builder


def fit(parts,d):
    for i,s in enumerate((-1,1)):
        for x,y,u in product((-.21,.21),(10.39,10.61),(.16,.34)):
            p = [x,y,28+s*(u+d*x)]
            for m in (parts[0],parts[1],parts[2+i]):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('d',[0,.12,.2])
def test_stock(d):
    parts = [m for _,m in truss(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(18+.42*1.2*.55+.9*1.2*8+2*.7*.22*.18)


@pytest.mark.parametrize('i,a',list(product(range(4),range(3))))
def test_damage(i,a):
    parts = [m for _,m in truss()]
    parts[i].apply_translation(.04*np.eye(3)[a])
    with pytest.raises(AssertionError):
        fit(parts,.12)


def test_wave_seams():
    turn = rotation_matrix(STEP,[0,1,0])
    for i in range(9):
        left = [m for r,m in roof(i) if r=='kawara'][15::16]
        right = [m for r,m in roof(i+1) if r=='kawara'][::16]
        assert len(left)==len(right)==24
        for a,b in zip(left,right):
            gap = np.linalg.norm(a.vertices[:,None]-b.apply_transform(turn).vertices,axis=2)
            assert (gap<1e-8).sum()==4


def test_arena():
    c = Counter(r for r,_ in builder('andong_madang')())
    assert c['pendant']==c['nose']==45 and c['key']==90
    assert c['ray']==270 and c['kawara']==17280 and c['tread']==324
