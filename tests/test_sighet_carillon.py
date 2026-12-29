from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.sighet_carillon import course, yoke, members
from core.architecture.timber_monuments import builder


def fit(parts):
    def meet(m,*p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for i,j,t,u,y in product((0,1),(0,1),(-1,1),(0,1),(0,.5)):
        for m in (parts[i*2],parts[j*2+1]):
            meet(m,(2*j-1)*(4.6+.5*u),y,(2*i-1)*4.9+t*(.14+.1*u))
    for i,x in enumerate((-2.6,0,2.6)):
        strap,key = parts[5+2*i:7+2*i]
        for s,t,y in product((-1,1),(-1,1),(0,.8)):
            for m in (parts[4],strap):
                meet(m,x+s*.2,y,t*.18)
            meet(strap,x+s*.11,.8 if not y else 1.04+.18*t*.18,t*.18)
            meet(key,x+s*.11,.8 if not y else 1.04+.18*t*.69,t*.69)


@pytest.mark.parametrize('part,axis',list(product(range(11),range(3))))
def test_displaced(part,axis):
    stock = [m for _,m in (*course(),*yoke())]
    fit(stock)
    stock[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(stock)


def test_stock_and_straight_substitution():
    stock = [m for _,m in (*course(),*yoke())]
    assert sum(m.volume for m in stock[:4])==pytest.approx((10.4**2-9.2**2)*.5)
    assert stock[4].volume==pytest.approx((9.8*.8-3*.4*.36)*.8)
    assert stock[5].volume==pytest.approx(.68*.6*.45+.36*(.4*1.35-.22*.24))
    assert stock[6].volume==pytest.approx(.22*.24*1.38)
    v = stock[6].vertices
    v[v[:,1]>.81,1] = 1.04
    with pytest.raises(AssertionError):
        fit(stock)


def test_court():
    assert builder('sighet_carillon') is members
    c = Counter(r for r,m in members())
    assert c['tail']==c['socket']==4*(26+2*(18+12+7))
    assert c['yoke']==21 and c['wedge']==c['strap']==c['clapper']==63
    assert c['bronze']==63*48 and c['pier']==84
    assert c['snow']+c['slate']+c['blue']>40000
