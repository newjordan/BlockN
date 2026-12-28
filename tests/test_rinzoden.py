from collections import Counter, defaultdict
from itertools import product
from math import pi
import numpy as np
import pytest
from core.architecture import rinzoden as r, timber_monuments


def stock():
    p = defaultdict(list)
    for role,m in r.socket(0):
        p[role].append(m)
    return p


def fit(p):
    key, = p['oakkey']
    beam, = p['spoke']
    lower,upper = p['fork']
    assert np.allclose(beam.bounds,[[-.23,-.13,-3.75],[.23,.13,-.7]])
    assert key.bounds[0,1]<-.3 and key.bounds[1,1]>.3
    for part,limits in [(lower,[-.3,-.13]),(beam,[-.13,.13]),(upper,[.13,.3])]:
        assert np.allclose(part.bounds[:,1],limits)
        for a,b in product((-1,1),repeat=2):
            pair = key.vertices[(a*key.vertices[:,0]>0)&(b*(key.vertices[:,2]+1.2)>0)]
            u,v = pair
            for y in limits:
                point = u+(v-u)*(y-u[1])/(v[1]-u[1])
                assert np.linalg.norm(part.vertices-point,axis=1).min()<1e-7
    for s,jaw in zip((-1,1),p['jaw'],strict=True):
        for radius,y in product((.7,1.6),(-.13,.13)):
            for x in (s*.23,s*radius*r.SPLAY):
                assert np.linalg.norm(jaw.vertices-[x,y,-radius],axis=1).min()<1e-7


def test_socket():
    p = stock()
    fit(p)
    # Full octant minus the through bore, plus spoke extension beyond the hub.
    timber = sum(m.volume for role,ms in p.items() if role!='oakkey' for m in ms)
    assert np.isclose(timber,(1.6**2-.7**2)*r.SPLAY*.6-.16*.08*.6+2.15*.46*.26)


@pytest.mark.parametrize('fault',['lost','withdrawn','oakkey','fork','jaw','spoke'])
def test_damage(fault):
    p = stock()
    if fault=='lost':
        p['oakkey'].clear()
    elif fault=='withdrawn':
        p['oakkey'][0].apply_translation([0,.09,0])
    else:
        p[fault][0].apply_translation([.05,0,.08])
    with pytest.raises((AssertionError,ValueError)):
        fit(p)


@pytest.mark.parametrize('angle',[0,pi/16,pi/8,pi/4])
def test_sweep(angle):
    count = Counter()
    for role,m in r.rotor(angle):
        count[role] += 1
        assert np.linalg.norm(m.vertices[:,[0,2]],axis=1).max()<5.65
        if role=='spoke':
            tip = m.vertices[np.linalg.norm(m.vertices[:,[0,2]],axis=1)>3]
            if count[role]==1:
                assert np.allclose(tip.mean(0),[-3.75*np.sin(angle),1.63,-3.75*np.cos(angle)])
    assert count['spoke']==count['oakkey']==48 and count['drawer']==1296


def test_hall():
    c = Counter(role for role,m in timber_monuments.builder('rinzoden')())
    assert c['fanrib']==c['kawara']==13056
    assert c['board']==768 and c['kusabi']==192 and c['oakkey']==48
