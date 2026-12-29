from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.sendai_hoshi import spider, members
from core.architecture.timber_monuments import builder


def fit(stock):
    lower,upper,shaft,draw,lock = stock
    for flip,(arm,key,base) in enumerate(((lower,draw,-.28),(upper,lock,.14))):
        for m,ends in ((arm,[-.4,-.18,.18,.4]),(shaft,[-.18,.18]),(key,[-.59,.59])):
            for a,d in product((-.08,.08),ends):
                for y in (base,base+.14+.11*d):
                    p = [d,y,a] if flip else [a,y,d]
                    assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
        for x,z in product((-.4,.4),repeat=2):
            assert np.linalg.norm(arm.vertices-[x,0,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part,axis',list(product(range(5),range(3))))
def test_shift(part,axis):
    stock = [m for _,m in spider()]
    fit(stock)
    stock[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(stock)


@pytest.mark.parametrize('part',[-1,-2])
def test_straight_key(part):
    stock = [m for _,m in spider()]
    # Cross union plus exposed shaft and projecting draw-key ends.
    assert sum(m.volume for m in stock)==pytest.approx((6-.8)*.8**2+1.86*.36**2+2*.38*.16*.14)
    v = stock[part].vertices
    v[v[:,1]>v[:,1].min()+.01,1] = v[:,1].min()+.14
    with pytest.raises(AssertionError):
        fit(stock)


def test_palace():
    assert builder('sendai_hoshi') is members
    c = Counter()
    rails = []
    for r,m in members():
        c[r]+=1
        if r=='nuki':
            rails.append(m.bounds)
        if r=='shaft':
            lo,hi = rails[-1]
            assert m.bounds[1,1]==pytest.approx(lo[1])
            assert np.all(m.bounds[0,::2]>=lo[::2]) and np.all(m.bounds[1,::2]<=hi[::2])
    assert c['spire']==7 and c['shaft']==c['draw']==c['lock']==63
    assert c['bamboo']==1512 and c['taruki']==11200
