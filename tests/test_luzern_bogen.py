from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.luzern_bogen import rib, span
from core.architecture.timber_monuments import builder


def check(parts):
    for i in range(9):
        left,key,right = parts[2*i:2*i+3]
        x = 4*i-16
        for dx,dy in [(-.3,-.8),(.3,-.34),(-.3,-.12),(.3,.12),(-.3,.57),(.3,.8)]:
            for z in (-.38,.38):
                h = np.interp(x+dx,range(-16,17,4),[-.3-.03*t*t for t in range(-16,17,4)])
                if abs(x+dx)>16:
                    h = -7.98-(abs(x+dx)-16)*4.32/3.5
                for m in (left,right):
                    assert np.linalg.norm(m.vertices-[x+dx,h+dy,z],axis=1).min()<1e-7
        for v in key.vertices:
            p = v.copy()
            p[2] = np.sign(v[2])*.38
            assert abs(v[2])==pytest.approx(.56)
            if abs(v[0]-x)>.01:
                m = left if v[0]<x else right
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-7


@pytest.mark.parametrize('part,axis',list(product(range(3),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in rib()]
    check(parts)
    parts[8+part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        check(parts)


def test_closure():
    parts = [m for _,m in rib()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(40*1.6*.76+9*.24**2*.36)
    for role,m in span():
        if role=='spandrel':
            assert m.is_volume and m.bounds[1,1]==pytest.approx(.5)


def test_crossing():
    c = Counter(role for role,_ in builder('luzern_bogen')())
    assert c['oak']==c['larch']==125 and c['drift']==225
    assert c['deck']==200 and c['joist']==400 and c['landing']==4
    assert c['kawara']==50*36*12+4*8*40*20
