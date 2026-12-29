from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hamamatsu import hub, members
from core.architecture.timber_monuments import builder


def fit(parts):
    for i in range(4):
        arm,key = parts[2+2*i:4+2*i]
        for m,levels in [(parts[0],[-.6,-.23]),(parts[1],[.23,.6]),
                         (arm,[-.23,.23]),(key,[-.88,.88])]:
            for y,z in product(levels,[-.12,.12]):
                for x in (.55,.75+.075*y):
                    p = [(x,z,-x,-z)[i],y,(z,-x,-z,x)[i]]
                    assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


def test_stock():
    parts = [m for _,m in hub()]
    fit(parts)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4*1.2+8*.7*.64+4*.56*.2*.24)


@pytest.mark.parametrize('i,d',list(product(range(10),range(3))))
def test_shift(i,d):
    parts = [m for _,m in hub()]
    parts[i].apply_translation(np.eye(3)[d]*.02)
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('i',[3,5,7,9])
def test_inverted_tusk(i):
    parts = [m for _,m in hub()]
    parts[i].vertices[:,1] *= -1
    with pytest.raises(AssertionError):
        fit(parts)


def test_wings():
    assert builder('hamamatsu') is members
    n = Counter(r for r,_ in members())
    assert n['upper']==n['lower']==385
    assert n['tusk']==n['tongue']==n['bridle']==1540
    assert n['mast']==189 and n['batten']==14070 and n['bench']==7392
