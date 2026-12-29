from collections import Counter
from math import atan
import numpy as np
import pytest
from core.architecture.timber_monuments import builder
from core.architecture.uji_hatsu import chest, roll, shoe


def fit(parts):
    for s,m in zip((-1,1),parts):
        for z in (-.26,.26):
            for y,w in ((.56,.2),(.76,.1),(.96,.2)):
                assert np.linalg.norm(m.vertices-[s*w,y,z],axis=1).min()<1e-9
                for end in (-.36,.36):
                    assert np.linalg.norm(parts[2].vertices-[s*w,y,end],axis=1).min()<1e-9
            assert np.linalg.norm(m.vertices-[0,0,z],axis=1).min()<1e-9


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in shoe()]
    fit(parts)
    parts[index].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in shoe()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    hollow = sum((i*i+(i+1)**2)/20000 for i in range(-20,20))
    assert sum(m.volume for m in parts)==pytest.approx((4*1.15-hollow)*.52+.3*.4*.2)


def test_walk():
    for a in np.linspace(-.32,.32,65):
        for role,m in chest(a):
            if role=='track':
                continue
            assert m.bounds[0,1]>=-1e-9
            if role==('heel' if a>0 else 'toe'):
                contacts = m.vertices[abs(m.vertices[:,1])<1e-9]
                assert len(contacts)>=2 and np.max(abs(contacts[:,0]))<3
    for i in range(-16,16):
        a = atan((2*i+1)/100)
        np.testing.assert_allclose(roll(a-1e-9),roll(a+1e-9),atol=5e-9)
    with pytest.raises(ValueError):
        roll(.33)


def test_palace():
    c = Counter(r for r,_ in builder('uji_hatsu')())
    assert c['sole']==12 and c['track']==c['butterfly']==24
    assert c['ridge']==6 and c['tread']==80 and c['kusabi']==216 and c['kawara']>38000
