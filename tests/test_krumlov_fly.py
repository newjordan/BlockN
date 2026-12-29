from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.krumlov_fly import spindle, members, flight
from core.architecture.timber_monuments import builder


def fit(parts,draw):
    arbor = parts[0][1]
    for side,index in [(-1,1),(1,4)]:
        key = parts[index][1]
        assert np.allclose(key.bounds[:,0],np.array([-10,10])+side*draw)
        for z in (-.07,.07):
            for y in (.23,.3):
                assert any(np.all(np.isclose(arbor.vertices,[10,side*y,z]),axis=1))
            for y in (.23,.4):
                assert any(np.all(np.isclose(key.vertices,[-10+side*draw,side*y,z]),axis=1))
            for x,(_,half) in zip((-6,6),parts[index+1:index+3],strict=True):
                for y in (.3,.4):
                    for end in (x-1,x+1):
                        assert any(np.all(np.isclose(half.vertices,[end,side*y,z]),axis=1))


@pytest.mark.parametrize('draw',np.linspace(0,21,22))
def test_feathers(draw):
    p = list(spindle(draw))
    fit(p,draw)
    assert all(m.area_faces.min()>1e-7 and m.is_volume for _,m in p)


@pytest.mark.parametrize('i,k',list(product(range(7),range(3))))
def test_damage(i,k):
    p = list(spindle())
    p[i][1].apply_translation(.019*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(p,0)


def test_stock_and_journals():
    p = list(spindle())
    area = .6**2-2*.07**2
    assert p[0][1].volume==pytest.approx(20*(area-2*.14*.07))
    assert p[1][1].volume==pytest.approx(20*.17*.14)
    for r,m in p:
        if r in ('shell','lower'):
            assert m.volume==pytest.approx(1.6**2-2*.4**2-area-2*.14*.1)
    drums = [m for r,m in flight(18) if r in ('journal','bush')]
    for journal,bush in zip(drums[::2],drums[1::2]):
        assert np.all(journal.bounds[0,0]<bush.bounds[:,0])
        assert np.all(journal.bounds[1,0]>bush.bounds[:,0])
        assert np.linalg.norm(journal.vertices[:,1:],axis=1).max()<np.linalg.norm(
            bush.vertices[:,1:],axis=1).min()*np.cos(np.pi/24)


def test_theatres():
    assert builder('krumlov_fly') is members
    c = Counter(r for r,_ in members())
    assert c['arbor']==35 and c['feather']==c['shell']==c['lower']==70
    assert c['box']==480 and c['line']==70 and c['mast']==90
    assert c['rafter']==1000 and c['seam']==1920
