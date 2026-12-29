from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.pagaruyung_songket import frame, lock, members, canopy
from core.architecture.timber_monuments import builder


def fit(parts):
    fork,tongue,*keys = parts
    for s,key in zip((-1,1),keys):
        for m,depths in ((fork,(-.95,-.27,.27,.95)),(tongue,(-.27,.27)),(key,(-.95,.95))):
            for z,x in product(depths,(s*.12,s*.36)):
                for y in (.34,.57+s*z*.1):
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part,axis',list(product(range(4),range(3))))
def test_shift(part,axis):
    stock = [m for _,m in lock()]
    fit(stock)
    stock[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(stock)


def test_stock():
    stock = [m for _,m in lock()]
    assert sum(m.volume for m in stock)==pytest.approx(1.9*1.2+.54*.4+2*1.1)
    v = stock[-1].vertices
    v[v[:,1]>.4,1] = .57
    with pytest.raises(AssertionError):
        fit(stock)


def test_bearings():
    beds = {x:[] for x in range(-60,61,4)}
    for role,m in canopy():
        if role=='spine':
            x = round(m.bounds[:,0].mean()/4)*4
            if x in beds and abs(m.bounds[:,0].mean()-x)<.5:
                beds[x].append(m.bounds[0,1])
    for x,bed in beds.items():
        fork,tongue,_,_,left,right = [m for r,m in frame(x) if r in ('fork','tongue','kusabi','cruck')]
        assert bed==pytest.approx([tongue.bounds[1,1]]*4)
        for i,m in enumerate((left,right)):
            assert m.bounds[1-i,2]==pytest.approx(fork.bounds[i,2])
            assert m.bounds[:,1]==pytest.approx([6,fork.bounds[1,1]])


def test_court():
    assert builder('pagaruyung_songket') is members
    c = Counter(r for r,m in members())
    assert c['tip']==9+4*2 and c['cruck']==62 and c['tongue']==31 and c['kusabi']==62
    assert c['roller']==60 and c['pick']==870 and c['stilt']==217
