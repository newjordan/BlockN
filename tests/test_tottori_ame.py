from collections import Counter
from math import dist, sin, cos
import numpy as np
import pytest
from core.architecture.tottori_ame import runner, height, pleat, P,H
from core.architecture.timber_monuments import builder


def fit(parts,a):
    guide,shell,left,right,bar = parts
    def vertex(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-9
    for s,key in zip((-1,1),(left,right)):
        for t in (-1,1):
            y = height(a)-.5+t*.18
            for z in (-1,1):
                vertex(guide,.55*s,height(.2 if t>0 else 1.1)-.5+t*.18,.14*z)
                vertex(shell,1.1*s,y,.14*z)
                vertex(bar,1.1*s,y,.14*z)
                vertex(bar,s*(1.29+t*.036),y,.08*z)
                vertex(key,s*(1.29+t*.072),y+t*.18,.08*z)


@pytest.mark.parametrize('i',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(i,axis):
    parts = [m for _,m in runner(.5)]
    fit(parts,.5)
    parts[i].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.5)


def test_travel():
    for a in np.linspace(.2,1.1,51):
        parts = [m for _,m in runner(a)]
        fit(parts,a)
        assert height(1.1)-1e-9<=height(a)<=height(.2)+1e-9
        assert dist((1.1,height(a)),(1.1+5*cos(a),H-5*sin(a)))==pytest.approx(6)
        for d in range(13):
            r,h,f = pleat(a,d)
            assert dist((r,h,0),(r*cos(P/2),h+f,r*sin(P/2)))==pytest.approx(2*(1.1+d)*sin(P/4))
    with pytest.raises(ValueError):
        height(1.11)


def test_stock():
    g,c,l,r,b = [m for _,m in runner(.5)]
    assert all(m.is_volume and m.body_count==1 for m in (g,c,l,r,b))
    assert g.volume==pytest.approx(1.21*(H+1)-1.1*.28*(height(.2)-height(1.1)+.36))
    assert c.volume==pytest.approx((2.2**2-1.21)*1.23-1.1*.36*.28)
    assert b.volume+l.volume+r.volume==pytest.approx(2.9*.36*.28+2*.19*.36*.16)


def test_palace():
    c = Counter(r for r,_ in builder('tottori_ame')())
    assert c['shuttle']==8 and c['tusk']==16 and c['stay']==c['rib']==192
    assert c['seat']==1920 and c['kusabi']==72
