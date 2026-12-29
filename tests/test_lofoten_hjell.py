from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.lofoten_hjell import shears
from core.architecture.timber_monuments import builder


def fit(parts,h,t):
    for i,(_,m) in enumerate(parts):
        for d in ((-.34,.34) if i<2 else [(-.34,.34)[i-2]]):
            for a,b,z in product((-t,t),(-t,t),[(-.48,0),(0,.48),(-.73,.73),(-.73,.73)][i]):
                assert np.linalg.norm(m.vertices-[a,h+d+b,z],axis=1).min()<1e-8


@pytest.mark.parametrize('h,t',[(14,.08),(18,.12),(22,.105)])
def test_stock(h,t):
    parts = list(shears(h,t))
    fit(parts,h,t)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx((h+2.8)*1.1*.96+8*t*t*.5)
    for _,m in parts[:2]:
        assert m.euler_number==-2
        for z in np.unique(m.vertices[:,2]):
            n = m.face_normals[(m.triangles[:,:,2]==z).all(1),2]
            assert np.all(n*n[0]>.999)


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = list(shears())
    parts[i][1].apply_translation(.05*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,22,.105)


def test_harbour():
    c = Counter(r for r,m in builder('lofoten_hjell')())
    assert c['spruce']==c['heart']==65 and c['peg']==130
    assert c["pile"]==270
    assert c['ridge']==5 and c['rail']==66 and c['wind']==120
    assert c['cod']==c['tail']==2*c['twine']==11088
