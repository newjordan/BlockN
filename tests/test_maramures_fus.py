from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.maramures_fus import scissors, spindle
from core.architecture.timber_monuments import builder


def fit(parts,t):
    for i,(_,m) in enumerate(parts):
        for z in ((-.4,0),(0,.4),(-.74,-.4,0,.4,.74))[i]:
            for s,r in product((-1,1),repeat=2):
                u,v = s*(.18-t*z),r*.18
                assert np.linalg.norm(m.vertices-[(u+v)/2,(v-u)/2,z],axis=1).min()<1e-8


@pytest.mark.parametrize('t',[.02,.08,.14])
def test_lap(t):
    parts = list(scissors(t))
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(2*9*1.1*.8-.5*1.1**2*.8+.5*.36**2*.68)


@pytest.mark.parametrize('i,d',list(product(range(3),repeat=2)))
def test_damage(i,d):
    parts = list(scissors())
    parts[i][1].apply_translation(np.eye(3)[d]*.03)
    with pytest.raises(AssertionError):
        fit(parts,.08)


def test_porch():
    a,b,m = [m for _,m in spindle(0,0,6)]
    assert m.is_volume and a.bounds[1,1]==m.bounds[0,1] and b.bounds[0,1]==m.bounds[1,1]
    assert m.extents[0]==pytest.approx(.6*2**.5)
    c = Counter(role for role,_ in builder('maramures_fus')())
    assert c['wedge']==c['rise']==c['fall']==20 and c['twist']==76
    assert c["outrigger"]==24
    assert c["rib"]==8*2*(25+17*2) and c['seat']==64
