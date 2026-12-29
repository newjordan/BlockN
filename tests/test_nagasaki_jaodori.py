from collections import Counter
from math import atan2, pi
import numpy as np
import pytest
from core.architecture.nagasaki_jaodori import knuckle, link, members, wave
from core.architecture.timber_monuments import builder


def fit(parts):
    *eyes,head,shaft,tail,key = parts
    for eye,(lo,hi) in zip(eyes,[(-.42,-.21),(.21,.42),(-.2,.2),(.43,.63),(.64,.84)]):
        bore = eye.vertices[np.linalg.norm(eye.vertices[:,:2],axis=1)<.22]
        assert len(bore)==64
        assert np.allclose(np.linalg.norm(bore[:,:2],axis=1),.157)
        assert np.allclose(eye.bounds[:,2],[lo,hi])
    assert np.allclose(shaft.bounds,[[-.15,-.15,-.42],[.15,.15,.84]])
    assert np.allclose(head.bounds,[[-.24,-.24,.84],[.24,.24,.94]])
    assert np.allclose(tail.bounds,[[-.1,-.1,-.74],[.1,.1,-.42]])
    assert np.allclose(key.bounds[:,0],[-.31,.31])
    for p in key.vertices:
        assert np.linalg.norm(tail.vertices-[np.sign(p[0])*.1,*p[1:]],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(9))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    stock = [m for _,m in knuckle(.24,-.3,.6,1)]
    fit(stock)
    stock[part].apply_translation(np.eye(3)[axis]*.025)
    with pytest.raises(AssertionError):
        fit(stock)


def test_shoulder_contact_and_cotter():
    for k in range(-2,3):
        for i in range(-8,8):
            dy = wave(i+1,k)-wave(i,k)
            a,b = atan2(dy,6),atan2(dy+3,6)
            left = [m for _,m in knuckle(0,a,b,1)]
            right = [m for _,m in knuckle(a,0,b,-1)]
            fit(left)
            fit(right)
            assert left[-2].volume+left[-1].volume==pytest.approx(.2*.2*.32+.42*.08*.12)
            for web in (False,True):
                rise = dy+3*web
                ends = link(rise,web)[1].vertices
                for eye,offset in [(left[3 if web else 2],[0,0,0]),(right[3 if web else 0],[6,rise,0])]:
                    # End centres coincide in elevation; leaf thickness differs from chord.
                    pts = eye.vertices[:,:2]+offset[:2]
                    distances = np.linalg.norm(ends[:,None,:2]-pts,axis=2).min(1)
                    assert (distances<1e-8).sum()==4
    assert .157*np.cos(pi/32)>.15


def test_procession():
    assert builder('nagasaki_jaodori') is members
    c = Counter(role for role,m in members())
    assert c['cotter']==c['axle']==340
    assert c['hashira']==c['strut']==170
    assert c['web']==160 and c['chord']==320
    assert c['jade']+c['scale']==26880
    assert c['lamp']+c['gold']==1760
