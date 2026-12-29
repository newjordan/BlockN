from collections import Counter
from itertools import product
import numpy as np
import pytest
from trimesh.transformations import rotation_matrix
from core.architecture.thingvellir_logberg import bent,bay,STEP
from core.architecture.timber_monuments import builder


def fit(parts,draft):
    def seat(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for i,s in enumerate((-1,1)):
        for y,z in product((10.2,10.8),(-.18,.18)):
            for m in (parts[i],parts[2]):
                seat(m,[s*5.6,y,z])
            for m in (parts[3+i],parts[2]):
                seat(m,[s*6.4,y,z/2])
                seat(m,[s*(6.7+draft*(y-10.5)),y,z/2])


@pytest.mark.parametrize('d',[.05,.16,.25])
def test_stock(d):
    parts = [m for _,m in bent(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        2*.8*.8*10+11.2*.8+2*(.6*.36*.6+.3*.18*(1.8-.6)))


@pytest.mark.parametrize('i,a',list(product(range(5),range(3))))
def test_damage(i,a):
    parts = [m for _,m in bent()]
    parts[i].apply_translation(.04*np.eye(3)[a])
    with pytest.raises(AssertionError):
        fit(parts,.16)


def test_aisle_seam():
    left = [m for r,m in bay(False) if r=='deck']
    right = [m.apply_transform(rotation_matrix(STEP,[0,1,0])) for r,m in bay(True) if r=='deck']
    assert len(left)==len(right)==20
    for a,b in zip(left,right):
        gap = np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)
        assert (gap<1e-8).sum()==4


def test_assembly():
    counts = Counter(r for r,_ in builder('thingvellir_logberg')())
    assert counts['oak']==counts['tusk']==18 and counts['tie']==9
    assert counts['bench']==432 and counts['pier']==51
    assert counts['grass']+counts['moss']+counts['lichen']==8160
