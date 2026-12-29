from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.andong_hahoe import gongpo, gallery, STEP
from core.architecture.timber_monuments import builder
from trimesh.transformations import rotation_matrix


def fit(parts,f):
    for m,levels in zip(parts,[(0,.3),(.3,.6),(0,.6)],strict=True):
        for h,s,t in product(levels,(-1,1),(-1,1)):
            a = .08+f*h/.6
            assert np.linalg.norm(m.vertices-[s*a,h,t*a],axis=1).min()<1e-9


@pytest.mark.parametrize('l,f',list(product(range(3),(.01,.03,.06))))
def test_lap(l,f):
    parts = [m for _,m in gongpo(l,f)]
    fit(parts,f)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.6*.44*(3+l*2.4+1.72-.44))


@pytest.mark.parametrize('i,k',list(product(range(3),repeat=2)))
def test_damage(i,k):
    parts = [m for _,m in gongpo(1)]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.03)


def test_wing_mitres():
    counts = Counter(role for role,_ in builder('andong_hahoe')())
    assert counts['outreach']==counts['plug']==counts['crossarm']==297
    assert counts['kawara']==counts['cap']==9900
    for i in (-16,0,15):
        a,b = [next(m for role,m in gallery(2,j) if role=='ridge') for j in (i,i+1)]
        b.apply_transform(rotation_matrix(STEP,[0,1,0]))
        assert (np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)<1e-8).sum()==4
