from collections import Counter
import numpy as np
import pytest
from core.architecture.alkmaar_waag import members, scale, rocker, PIVOTS
from core.architecture.timber_monuments import builder


def check(parts,a):
    c,s = np.cos(a),np.sin(a)
    def seat(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    lever = parts[2]
    for i,x in enumerate(PIVOTS):
        back = parts[3+3*i]
        for side in (-1,1):
            blade = parts[3+3*i+(3+side)//2]
            socket = parts[{0:0,-7:12,7:67}[x]+(side+1)//2]
            for z in (.98,1.62):
                seat(socket,[x*c,x*s,z*side])
            for z in (.5,1.85):
                seat(blade,[x*c,x*s,z*side])
            for u in (x-.22,x+.22):
                for y in (.7,1.3):
                    p = [u*c-y*s,u*s+y*c]
                    seat(back,[*p,side*1.85])
                    seat(lever,[*p,side*.5])
                    if y==.7:
                        seat(blade,[*p,side*1.85])
                        assert p[1]-x*s>abs(p[0]-x*c)*2/3


@pytest.mark.parametrize('index',[0,1,*range(2,14),67,68])
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in scale(8)]
    check(parts,np.radians(8))
    parts[index].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        check(parts,np.radians(8))


def test_motion():
    for a in np.linspace(-10,10,41):
        parts = [m for _,m in scale(a)]
        check(parts,np.radians(a))
        assert min(m.bounds[0,1] for m in parts[12:])>-9
    lever,*stock = [m for _,m in rocker()]
    assert lever.volume+sum(m.volume/3.7 for m in stock[::3])==pytest.approx(16*1.1)
    with pytest.raises(ValueError):
        list(scale(11))


def test_exchange():
    assert builder('alkmaar_waag') is members
    c = Counter(role for role,m in members())
    assert c['lever']==15 and c['knife']==c['socket']==90
    assert c['gouda']+c['edam']==900 and c['bearer']==60
    assert c['pantile']+c['clay']==45760 and c['king']==65
