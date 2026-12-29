from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.visby_vind import members, scarf
from core.architecture.timber_monuments import builder


def check(parts,d=0):
    a,b,*pins = parts
    for s,pin in zip((-1,1),pins):
        for m,ys in ((a,[3.84,4]),(b,[4,4.16]),(pin,[3.8,4.2])):
            for y,u,v in product(ys,(-1,1),(-1,1)):
                w = .05*(1+1.5*(y-4))
                p = [u*w,y,d+.38*s+v*w]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('d',np.linspace(-.48,.48,17))
def test_stagger(d):
    parts = [m for _,m in scarf(d)]
    check(parts,d)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.48*.32*4+2*.01*(.4*(1+.3**2/3)-.32*(1+.24**2/3)))
    assert .24 < 3.84*np.tan(np.pi/48)


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in scarf()]
    parts[i].apply_translation(.02*np.eye(3)[k])
    with pytest.raises(AssertionError):
        check(parts)


def test_reverse_pin():
    parts = [m for _,m in scarf()]
    parts[-1].vertices[:,1] = 8-parts[-1].vertices[:,1]
    with pytest.raises(AssertionError):
        check(parts)


def test_waterfront():
    assert builder('visby_vind') is members
    counts = Counter(role for role,_ in members())
    assert counts['heel']==counts['toe']==240 and counts['trenail']==480
    assert counts['mast']==864 and counts['kawara']==25600
    assert counts['spoke']==120 and counts['bearing']==10
