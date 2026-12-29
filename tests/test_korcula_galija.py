from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.korcula_galija import keel, members
from core.architecture.timber_monuments import builder


def fit(parts):
    top,left,right,bottom = parts
    for s,dog in [(-1,left),(1,right)]:
        for x,dz in product((-.15,.15),(-.11,.11)):
            for m,levels in [(top,(0,.45)),(bottom,(-.45,0)),(dog,(-.59,.59))]:
                for y in levels:
                    p = [x,y,s*(.45+.32*y)+dz]
                    assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9


def test_recovery():
    parts = [m for _,m in keel(2)]
    fit(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(12*.86*.9+2*.28*.3*.22)


@pytest.mark.parametrize('i,axis',list(product(range(4),range(3))))
def test_damage(i,axis):
    parts = [m for _,m in keel(2)]
    parts[i].apply_translation(.02*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_reversed():
    with pytest.raises(AssertionError):
        fit([m for _,m in keel(2,-.32)])


@pytest.mark.parametrize('lift',np.linspace(0,.98,15))
def test_extraction(lift):
    _,left,right,_ = [m for _,m in keel(2)]
    for s,m in [(-1,left),(1,right)]:
        m.apply_translation([0,lift,s*.32*lift])
        y,z = m.vertices[:,1:].T
        assert np.allclose(abs(z-s*(.45+.32*y)),.11)
        assert (s*z).min()>0


def test_arsenal():
    assert builder('korcula_galija') is members
    n = Counter(role for role,_ in members())
    assert n['dog']==80 and n['oak']+n['heart']==45
    assert n['rib']==5500 and n['arch']==2040 and n['post']==170
    assert n['tile']+n['clay']==19200
