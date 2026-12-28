from collections import Counter, defaultdict
from math import pi
import numpy as np
import pytest
from core.architecture import yuntai as y, timber_monuments


def cluster(angle):
    parts = defaultdict(list)
    for r,m in y.turn(y.fan(),angle):
        parts[r].append(m)
    return parts


def fit(p,angle):
    for role,stock in p.items():
        list(y.turn(((role,m) for m in stock),-angle))
    assert len(p['cantilever'])==len(p['transom'])==len(p['socket'])==3
    for i,(arm,cross,cup) in enumerate(zip(p['cantilever'],p['transom'],p['socket'])):
        x,h = .28*i,.36*i
        assert np.allclose(cup.bounds,[[x-.13,h,-.13],[x+.13,h+.12,.13]])
        assert np.isclose(arm.volume,.2*((x+.68)*.24-.024))
        assert np.isclose(cross.volume,.2*((1.12+.34*i)*.24-.024))
        for a in (-.1,.1):
            for b in (-.1,.1):
                for m,edge in ((arm,.36),(cross,.12)):
                    assert m.is_volume
                    for level in (.24,edge):
                        assert np.linalg.norm(m.vertices-[x+a,h+level,b],axis=1).min()<1e-7
        if i:
            prev = p['cantilever'][i-1].bounds
            assert np.isclose(prev[1,1],h) and prev[1,0]>=cup.bounds[1,0]
    assert len(p['earcup'])==len(p['outrigger'])==4
    for i,(ear,wing) in enumerate(zip(p['earcup'],p['outrigger'])):
        j = i//2
        assert np.isclose(ear.bounds[0,1],p['transom'][j].bounds[1,1])
        assert np.isclose(ear.bounds[1,1],wing.bounds[0,1])
        assert wing.bounds[1,0]<=p['transom'][j+1].bounds[0,0]+1e-8


@pytest.mark.parametrize('angle',[pi*i/4 for i in (1,3,5,7)])
def test_fan(angle):
    fit(cluster(angle),angle)


@pytest.mark.parametrize('role',['socket','cantilever','transom','earcup','outrigger','missing'])
def test_damage(role):
    p = cluster(pi/4)
    if role=='missing':
        p['transom'].pop()
    else:
        p[role][1].apply_translation([0,.045,0])
    with pytest.raises(AssertionError):
        fit(p,pi/4)


def test_gallery():
    assert timber_monuments.builder('yuntai') is y.members
    c = Counter(r for r,m in y.music())
    assert c['shell']==5 and c['lace']==240 and c['cantilever']==12
    assert c['column']==12 and c['kawara']==3000
    t = Counter(r for r,m in y.trestle())
    assert t['leg']==24 and t['sway']==60 and t['summer']==6
