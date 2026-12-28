from collections import Counter
import numpy as np
import pytest
from core.architecture.sighet_gates import yoke, chime, tent
from core.architecture.timber_monuments import builder


def seated(p):
    beam,left,a,right,b,bridge = p
    if not np.allclose(beam.bounds,[[-5,30,-.45],[5,30.8,.45]]):
        return False
    if not np.allclose(bridge.bounds,[[-1,29.1,-.36],[1,29.4,.36]]):
        return False
    for s,strap,key in [(-1,left,a),(1,right,b)]:
        x = s*.7
        if not np.allclose(strap.bounds,[[x-.18,29.4,-.2],[x+.18,31.22,.2]]):
            return False
        if not np.allclose(key.bounds,[[x-.11,30.8,-.72],[x+.11,31.1152,.72]]):
            return False
        for z in (-.2,.2):
            lip = strap.vertices[(strap.vertices[:,1]>30.81)&(strap.vertices[:,1]<31.2)&
                                 np.isclose(strap.vertices[:,2],z)]
            top = key.vertices[key.vertices[:,1]>30.81]
            h = np.polyval(np.polyfit(top[:,2],top[:,1],1),z)
            if not np.allclose(lip[:,1],h):
                return False
    return True


@pytest.mark.parametrize('i',range(6))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.025)
def test_damage(i,delta):
    p = [m for _,m in yoke()]
    assert seated(p)
    p[i].apply_translation(delta)
    assert not seated(p)


def test_draw():
    p = [m for _,m in yoke()]
    assert p[0].volume+2*.36*.4*.8 == pytest.approx(10*.8*.9)
    for i in (1,3):
        assert p[i].volume+p[i+1].volume*.4/1.44 == pytest.approx(.36*1.82*.4)
        p[i+1].vertices[:,2] *= -1
        assert not seated(p)
        p[i+1].vertices[:,2] *= -1
    assert all(m.is_volume for _,m in chime())


def test_precinct():
    roof = [m for _,m in tent(38,26,4.6,.12,92)]
    assert roof[0].bounds[0,1]==38 and roof[-1].bounds[1,1]==pytest.approx(64.105)
    counts = Counter(r for r,m in builder('sighet_gates')())
    assert counts['lintel']==12 and counts['braid']==4608
    assert counts['draw']==4 and counts['bronze']==2 and counts['shake']>12000
