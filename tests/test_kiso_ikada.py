from collections import Counter
from itertools import product
from math import cos, sin, pi
import numpy as np
import pytest
from core.architecture.kiso_ikada import catch, tooth, members
from core.architecture.timber_monuments import builder


def fit(parts):
    def meet(m,*p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for i,s in enumerate((-1,1)):
        for m,z in product(parts[2*i:2*i+2],(.32*s,.64*s)):
            for t in (-1,1):
                meet(m,.156*t,.6,z)
                for a in (.29,.42):
                    meet(m,a*t,.6-.105*t,z)
        meet(parts[4],.15,.6,.75*s)
        meet(parts[5],2,.6,.24*s)
        meet(parts[6],2,.87,.26*s)


@pytest.mark.parametrize('part,axis',list(product(range(7),range(3))))
def test_displaced(part,axis):
    stock = [m for _,m in catch()]+[tooth()]
    fit(stock)
    stock[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(stock)


def test_registers_and_release():
    stock = [m for _,m in catch()]+[tooth()]
    assert sum(m.volume for m in stock[:2])==pytest.approx(.32*(1.12*.8-16*.156**2*sin(pi/16)))
    v = stock[1].vertices
    v[np.isclose(v[:,1],.705),1] = .6
    with pytest.raises(AssertionError):
        fit(stock)
    for a in np.linspace(0,pi/6,33):
        m = dict(catch(a))['pawl']
        assert m.bounds[1,0]==pytest.approx(2*cos(a))
        assert m.bounds[0,1]>=.1999
        r = np.linalg.norm(m.vertices[:,:2]-[0,.6],axis=1)
        assert r.min()*cos(pi/32)>.15
    assert m.vertices[m.vertices[:,0]>1,1].min()>.87
    with pytest.raises(ValueError):
        list(catch(-.01))


def test_palace():
    assert builder('kiso_ikada') is members
    c = Counter(r for r,m in members())
    assert c['pawl']==c['axle']==80 and c['saddle']==c['bonnet']==160
    assert c['hinoki']==140 and c['tooth']==200 and c['runner']==40
    assert c['kawara']>18000 and c['hashira']==140
