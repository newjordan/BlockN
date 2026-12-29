from collections import Counter
from itertools import product
from math import tan
import numpy as np
import pytest
from core.architecture.hirosaki_hana import socket, members, STEP, flower
from core.architecture.timber_monuments import builder


def check(stock):
    hub,rib,key = stock
    for x,z in product((2.32,2.54),(-.15,.15)):
        for y in (.9,1.16+.24*z):
            for m in (hub,rib):
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-9
    for x,d in product((2.32,2.54),(-1,1)):
        z = d*x*tan(STEP/2)
        for y in (.9,1.16+.24*z):
            for m in (hub,key):
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-9
    for p in product((1.65,2.08),(.32,),(-.15,.15)):
        for m in (hub,rib):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9


@pytest.mark.parametrize('part,axis',list(product(range(3),range(3))))
def test_displacement(part,axis):
    stock = [m for _,m in socket()]
    check(stock)
    stock[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        check(stock)


def test_cross_key():
    stock = [m for _,m in socket()]
    assert sum(m.volume for m in stock)==pytest.approx((9-1.4**2)*tan(STEP/2)*1.4+.6*.69*.3)
    v = stock[-1].vertices
    v[v[:,1]>1,1] = 1.16
    with pytest.raises(AssertionError):
        check(stock)


def test_ring():
    hubs = [m for r,m in flower(17) if r=='hub']
    for i,m in enumerate(hubs):
        for y in (17,18.4):
            for r in (1.4,3):
                a = (i+.5)*STEP
                p = np.array([r*np.cos(a)/np.cos(STEP/2),y,r*np.sin(a)/np.cos(STEP/2)])
                for n in (m,hubs[(i+1)%20]):
                    assert np.linalg.norm(n.vertices-p,axis=1).min()<1e-9


def test_court():
    assert builder('hirosaki_hana') is members
    c = Counter(r for r,m in members())
    assert c['mast']==6 and c['hook']==c['key']==c['hub']==120
    assert c['vein']==c['purlin']==2880
