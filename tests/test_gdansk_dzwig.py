from collections import Counter
from itertools import product
from math import pi, sqrt
import numpy as np
import pytest
from core.architecture.gdansk_dzwig import members, hoist
from core.architecture.timber_monuments import builder


def check(parts,a,d):
    post,key,sill,pin,jib,weight,line,load = parts
    def at(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    # All three octagonal bores leave positive clearance even between vertices.
    assert .25*np.cos(pi/8)>.23
    for m,faces,t in [(post,(-.8,-.32,.32,.8),0),(jib,(-.31,.31),-a)]:
        for x,u in product(faces,np.arange(8)*pi/4+t):
            at(m,[x,4+.25*np.cos(u),.25*np.sin(u)])
    assert np.allclose(pin.bounds,[[-1,3.77,-.23],[1,4.23,.23]])
    for s,r in product((-1,1),repeat=2):
        at(sill,[.8*s,.8,.72*r])
        at(post,[.8*s,1.12-.096*s,.25*r])
        at(key,[1.1*s-d,1.12-.132*s,.25*r])
        at(key,[1.1*s-d,.8,.25*r])
    # The ballast and beam rotate together about X.
    c,b = np.cos(a),np.sin(a)
    for z in (-3.8,-2):
        at(weight,[.82,4-.45*c+z*b,z*c+.45*b])
    assert np.allclose(line.bounds.mean(0),[0,2.5+11.6*b-.45*c,11.6*c+.45*b])
    assert np.allclose(load.bounds.mean(0),line.bounds.mean(0)-[0,2,0])


@pytest.mark.parametrize('a,d',list(product(np.linspace(0,.19,11),[0,.5,1,1.9,2])))
def test_stroke(a,d):
    p = [m for _,m in hoist(a,d)]
    check(p,a,d)
    assert all(m.is_volume for m in p)
    hole = 2*sqrt(2)*.25**2
    assert p[0].volume==pytest.approx(1.6*1.44*4.8-.64*1.8*1.44-.96*hole-1.6*.32*.5)
    assert p[1].volume==pytest.approx(2.2*.5*.32)
    assert p[2].volume==pytest.approx((5.4*2.2-1.6*1.44)*.8)
    assert p[4].volume==pytest.approx(.62*(15.8*.9-hole))


@pytest.mark.parametrize('i,k',list(product(range(8),range(3))))
def test_damage(i,k):
    p = [m for _,m in hoist(.12)]
    p[i].apply_translation(.05*np.eye(3)[k])
    with pytest.raises(AssertionError):
        check(p,.12,0)


def test_palace():
    assert builder('gdansk_dzwig') is members
    counts = Counter()
    masts = []
    moving = []
    for r,m in members():
        counts[r]+=1
        if r=='mast':
            masts.append(m.bounds)
        if r in ('jib','ballast'):
            moving.append(m.bounds)
    for lo,hi in moving:
        assert not np.any(((np.array(masts)[:,0]<hi)&(np.array(masts)[:,1]>lo)).all(axis=1))
    assert counts['ridge']==5 and counts['tile']==20480
    assert counts['pivot']==counts['king']==counts['jib']==counts['key']==72
    assert counts['mast']==456
