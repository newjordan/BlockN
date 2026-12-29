from collections import Counter
import numpy as np
import pytest
from core.architecture.saimaa_jahti import keel, hall
from core.architecture.timber_monuments import builder


def fit(parts,offset):
    for i,d in enumerate((-21,-7,7,21)):
        z = offset+d
        for m in parts[i:i+2]:
            for x in (-.45,.45):
                for dz,y in [(-1.4,.32),(1.4,.68)]:
                    assert np.isclose(m.vertices,[x,y,z+dz]).all(1).any()
        for s,m in zip((-1,1),parts[5+i*2:7+i*2]):
            for x in (-.78,.78):
                for y in (.32,.68):
                    for p in (z+s*.18,z+.16*x):
                        assert np.isclose(m.vertices,[x,y,p]).all(1).any()


@pytest.mark.parametrize('index',range(13))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in keel(2)]
    fit(parts,2)
    parts[index].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,2)


@pytest.mark.parametrize('offset',[-2,2])
def test_stock(offset):
    parts = [m for _,m in keel(offset)]
    fit(parts,offset)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(64*.9+4*.66*.36**2)


@pytest.mark.parametrize('h',[20,27,34])
def test_lap(h):
    boards = [m for r,m in hall(h,2) if r in ('brass','tar','blue') and
              m.bounds[0,0]>0 and m.bounds[0,2]==0]
    assert len(boards)==20
    assert sum(m.volume for m in boards)==pytest.approx(8*.18)
    for a,b in zip(boards,boards[1:]):
        assert a.bounds[1,0]-b.bounds[0,0]==pytest.approx(.08)
        assert len(set(map(tuple,a.vertices.round(7))) & set(map(tuple,b.vertices.round(7))))==8


def test_regatta():
    c = Counter(r for r,_ in builder('saimaa_jahti')())
    assert c['heart']==18 and c['birch']==c['oak']==24
    assert c['runner']==36 and c['seat']==720 and c['rib']==4080
    assert c['tar']+c['blue']+c['brass']==15360
