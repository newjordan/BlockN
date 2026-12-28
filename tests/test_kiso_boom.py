from collections import Counter
from math import pi, cos, tan
import numpy as np
import pytest
from core.architecture.kiso_boom import gudgeon, gate
from core.architecture.timber_monuments import builder


def check(parts):
    for s,m,k in zip((-1,1),parts[:2],parts[2:4]):
        assert np.allclose(m.bounds,[[-.9,0,s*.275-.275],[.9,.6,s*.275+.275]])
        assert np.allclose(k.centroid,[s*.58,.3,0])
        for v in k.vertices:
            assert any(np.linalg.norm(p-v)<1e-7 for a in parts[:2] for p in a.vertices)
    for m,y in zip(parts[4:],(.3,.65)):
        assert np.allclose(m.centroid,[0,y,0])
    assert sum(m.volume for m in parts[:4])==pytest.approx(.6*(1.8*1.1-16*.24**2*tan(pi/16)))


@pytest.mark.parametrize('index',range(6))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.05)
def test_damage(index,shift):
    parts = [m for _,m in gudgeon()]
    check(parts)
    parts[index].apply_translation(shift)
    with pytest.raises(AssertionError):
        check(parts)


def test_swing():
    for angle in np.linspace(0,pi/2,91):
        stock = list(gate(angle))
        for s,p,b in zip((1,-1),[m for r,m in stock if r=='pintle'],[m for r,m in stock if r=='boom']):
            assert np.allclose(p.centroid,[8*s,.3,0])
            assert np.max(np.linalg.norm(p.vertices[:,[0,2]]-[8*s,0],axis=1))==pytest.approx(.24)
            assert np.min(s*b.vertices[:,0])>0
            assert b.bounds[0,1]==pytest.approx(.7)
            assert np.min(s*b.vertices[:,0])==pytest.approx(8-7.99*cos(angle)-.36*np.sin(angle))


def test_exchange():
    c = Counter(r for r,_ in builder('kiso_boom')())
    assert c['boom']==10 and c['butterfly']==20 and c['log']==210
    assert c['hashira']==382 and c['kusabi']==764
    assert c['kawara']==2*(34+295)*19+12*(19+97)*12
