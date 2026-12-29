from itertools import product
from collections import Counter
import pytest
import numpy as np
from core.architecture.samosir_huta import scissors, skin, BENTS
from core.architecture.timber_monuments import builder


def fit(parts,d):
    for (_,m),xs in zip(parts,[(-.55,0),(0,.55),(-.55,0,.55)],strict=True):
        for x,y,z in product(xs,(-d,d),(-d,d)):
            p = [x,y,z*(1+.24*x)]
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9


@pytest.mark.parametrize('d',[.1,.16,.23])
def test_lap(d):
    parts = list(scissors(d))
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(26*1.1*1.08+.78*4*d*d)
    for role,m in parts[:2]:
        x,y,z = m.vertices.T
        sign = -1 if role=="port" else 1
        assert np.max(abs(z-sign*.54*y))<=.54000001
        for y in (-1,1):
            assert np.linalg.norm(m.vertices-[0,y,0],axis=1).min()<1e-9


@pytest.mark.parametrize('i,j',list(product(range(3),range(3))))
def test_shift(i,j):
    parts = list(scissors())
    parts[i][1].apply_translation(np.eye(3)[j]*.05)
    with pytest.raises(AssertionError):
        fit(parts,.16)


def test_ridge():
    roles = Counter()
    edges = Counter()
    for role,m in builder('samosir_huta')():
        roles[role]+=1
        if role=='palm':
            for x,y,z in m.vertices:
                if abs(y-skin(x,z))<1e-7:
                    edges[x,z]+=1
    assert roles['port']==roles['starboard']==roles['drift']==len(BENTS)==21
    assert roles['pile']==147 and roles['step']==120
    assert roles['palm']==2464
    for x,z in product(range(-44,45),range(-14,15)):
        assert edges[x,z]==(1 if abs(x)==44 else 2)*(1 if abs(z)==14 else 2)
