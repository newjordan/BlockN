from collections import Counter
from itertools import product
import numpy as np
import pytest
from trimesh.transformations import rotation_matrix
from core.architecture.dorze_gamo import splice, course, STEP, radius
from core.architecture.timber_monuments import builder


def fit(parts,w):
    for i,(_,m) in enumerate(parts):
        for h in ([27,27.5],[27.5,28],[27,27.5,28])[i]:
            for a,b in product([-.5,.5],repeat=2):
                assert np.linalg.norm(m.vertices-[9+a*w,h,b*w],axis=1).min()<1e-9


@pytest.mark.parametrize('w',[.16,.28,.4])
def test_splice(w):
    parts = list(splice(w))
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(
        (9.6**2-8.4**2)*np.tan(np.pi/12)+w*w*(.3+4*.22))
    left,right,_ = [m for _,m in parts]
    left.apply_transform(rotation_matrix(-4*STEP,[0,1,0]))
    points = lambda m: set(map(tuple,m.vertices.round(8)))
    assert len(points(left)&points(right))==12


@pytest.mark.parametrize('i,d',list(product(range(3),range(3))))
def test_damage(i,d):
    parts = list(splice())
    parts[i][1].apply_translation(np.eye(3)[d]*.03)
    with pytest.raises(AssertionError):
        fit(parts,.28)


def test_weave():
    for j,p in product(range(80),range(2)):
        m = course(j,p)
        n = course(j,1-p).apply_transform(rotation_matrix(-STEP,[0,1,0]))
        points = lambda m: set(map(tuple,m.vertices.round(8)))
        assert len(points(m)&points(n))==4
        x,y,z = m.vertices.T
        assert np.all((x[z==0]-radius(y[z==0]))*(-1)**(j+p)>=.155-1e-9)


def test_baskets():
    c = Counter(role for role,_ in builder('dorze_gamo')())
    assert c['lower']==c['upper']==c['key']==60
    assert c['rib']==5*(48*9-3)
    assert c['bench']==540 and c['hearth']==5
    assert sum(c[k] for k in ('red','cream','brown','straw','honey'))==5*(48*78-48+32)
