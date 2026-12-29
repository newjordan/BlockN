from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hallstatt_fest import members, shoe, height, frame
from core.architecture.timber_monuments import builder


def check(parts):
    hammer,foot,*pins = parts
    for s,pin in zip((-1,1),pins):
        for m,depths in [(hammer,(-.6,-.24,.24,.6)),(foot,(-.24,.24)),(pin,(-.88,.88))]:
            for x,y,z in product((.56,.8),(-.86,-.64),depths):
                p = [s*x,y+.32*s*z,z]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
        for m in (hammer,foot):
            for z in (-.24,.24):
                assert np.linalg.norm(m.vertices-[s*.4,-1.2,z],axis=1).min()<1e-8


@pytest.mark.parametrize('index,axis',list(product(range(4),range(3))))
def test_displacement(index,axis):
    parts = [m for _,m in shoe()]
    check(parts)
    parts[index].apply_translation(np.eye(3)[axis]*.06)
    with pytest.raises(AssertionError):
        check(parts)


def test_stock_and_rake():
    parts = [m for _,m in shoe()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(6.5*1.6*1.2+2*.64*1.2+2*.56*.24*.22)
    v = parts[-1].vertices
    v[:,1] -= .64*v[:,2]
    with pytest.raises(AssertionError):
        check(parts)


@pytest.mark.parametrize('i',range(-3,4))
def test_bearings(i):
    h = height(i)
    for role,m in frame(h,16*i):
        if role=='mast':
            assert m.bounds[1,1]==pytest.approx(h-1.6)
        if role=='hammer':
            assert m.bounds[0,1]==pytest.approx(h-1.6)
        if role=='ray':
            assert m.bounds[0,1]==pytest.approx(h+.64)
            tip = m.vertices[np.isclose(m.vertices[:,1],m.bounds[1,1])].mean(0)
            assert tip[1]+abs(tip[0])==pytest.approx(h+16.55)


def test_procession():
    assert builder('hallstatt_fest') is members
    c = Counter(r for r,_ in members())
    assert c['hammer']==c['foot']==70 and c['pin']==140
    assert c['ray']==700 and c['seat']==2352 and c['salt']==1428
