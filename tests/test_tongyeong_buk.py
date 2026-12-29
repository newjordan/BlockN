from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.tongyeong_buk import hoop, beacon, members, T
from core.architecture.timber_monuments import builder


def fit(stock):
    for i in range(8):
        l,k,r = stock[3*i:3*i+3]
        for a,b in ((l,k),(k,r),(r,stock[(3*i+3)%24])):
            d = np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)
            assert (d<1e-9).sum()==4
        for y,w in [(0,.11),(.36,.28)]:
            v = k.vertices[k.vertices[:,1]==y]
            assert len(v)==4
            assert np.linalg.norm(v[0]-v,axis=1).max()==pytest.approx(np.hypot(w,.42))


@pytest.mark.parametrize('part,axis',list(product(range(24),range(3))))
def test_dislocation(part,axis):
    stock = [m for _,m in hoop()]
    fit(stock)
    stock[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(stock)


def test_parallel_substitution():
    stock = [m for _,m in hoop()]
    assert sum(m.volume for m in stock)==pytest.approx(8*T*(1.68**2-1.26**2)*.36)
    v = stock[1].vertices
    v[v[:,1]>0,0] *= .055/.14
    with pytest.raises(AssertionError):
        fit(stock)


def test_fork():
    (_,fork),(_,bed),*rest = beacon()
    assert fork.volume+bed.volume==pytest.approx(1.08*2.48+(3.44-1.08)*.48**2)
    for p in product((-.54,.54),(2,2.48),(-.24,.24)):
        assert np.linalg.norm(fork.vertices-p,axis=1).min()<1e-9
    assert np.allclose(bed.bounds,[[-1.72,2,-.24],[1.72,2.48,.24]])
    for _,m in rest[:24]:
        assert m.bounds[0,1]==pytest.approx(bed.bounds[1,1])


def test_quay():
    assert builder('tongyeong_buk') is members
    c = Counter(r for r,m in members())
    assert c['spire']==5 and c['fork']==c['bed']==42
    assert c['left']==c['right']==c['wedge']==672 and c['lace']==2688
