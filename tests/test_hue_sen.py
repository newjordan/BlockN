from collections import Counter
from itertools import product
from math import cos, pi, sin
import numpy as np
import pytest
from core.architecture.hue_sen import control, members
from core.architecture.timber_monuments import builder


def check(parts,t,a):
    track,shoe,pin,eye = [parts[r] for r in ('track','shoe','pin','eye')]
    def hit(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,d in product((-1,1),repeat=2):
        for y,w in [(-.3,.42),(0,.3)]:
            hit(track,[s*w,y,2*d])
            hit(shoe,[s*w,y,t+d*w])
    for m,y,h,r in [(shoe,-.3,.3,.1),(eye,0,.34,.1),(pin,-.3,.64,.099)]:
        p = m.vertices-[0,0,t]
        radial = np.linalg.norm(p[:,::2],axis=1)
        assert sum(abs(radial-r)<1e-8)==64
        assert p[:,1].min()==pytest.approx(y)
        assert p[:,1].max()==pytest.approx(y+h)
    for s in (-1,1):
        for r in ('eye','boom'):
            w = (.24 if r=='eye' else .12)*s
            hit(parts[r],[w*cos(a)+.24*sin(a),0 if r=='eye' else .04,t+.24*cos(a)-w*sin(a)])
    assert .099 < .1*cos(pi/32)
    assert np.allclose(parts['stem'].centroid,[5*sin(a),.815,t+5*cos(a)])


@pytest.mark.parametrize('t,a',list(product(np.linspace(-1.5,1.5,7),np.linspace(-.08,.08,5))))
def test_stroke(t,a):
    parts = dict(control(t,a))
    check(parts,t,a)
    assert parts['track'].volume==pytest.approx(4*(1.2*.48-.72*.3))
    assert parts['shoe'].volume==pytest.approx(.3*((.6**2+.6*.84+.84**2)/3-.16*sin(pi/16)))


@pytest.mark.parametrize('role,d',list(product(['track','shoe','eye','pin','boom','stem'],range(3))))
def test_damage(role,d):
    parts = dict(control(.8,.05))
    parts[role].apply_translation(.03*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts,.8,.05)


def test_undersized_foot():
    with pytest.raises(AssertionError):
        check(dict(control(0,0,.08)),0,0)


def test_palace():
    assert builder('hue_sen') is members
    counts = Counter(r for r,_ in members())
    assert counts['pool']==5 and counts['kawara']==20160 and counts['lamp']==168
    assert counts['mask']==counts['pin']==counts['track']==counts['shoe']==45
