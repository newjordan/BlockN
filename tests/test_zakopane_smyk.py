from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.zakopane_smyk import crossing, members
from core.architecture.timber_monuments import builder


def fit(stock,d=0):
    def vertex(i,*p):
        assert np.linalg.norm(stock[i].vertices-p,axis=1).min()<1e-8
    for i,s in enumerate((-1,1)):
        for t in (-.42,.42):
            x = (7.6-t)/2.4
            vertex(i,s*x,7.6-1.6*x,s*.44)
            x = (7.6-t)/.8
            vertex(i,-s*x,7.6-1.6*x,s*.44)
        vertex(2,0,.42,s*.44)
        vertex(2,s,1.22,s*.44)
        vertex(3,s*1.25-d,1.5,s*.37)
        vertex(4,s*1.25+d,2.3+.32*d,s*.37)
        for j in (3,4):
            v = stock[j].vertices
            plane = v[:,1]-.16*v[:,0]
            assert (plane.max() if j==3 else plane.min())==pytest.approx(1.9+.16*d)
            assert np.isclose(plane,1.9+.16*d).sum()==4
        vertex(5,s*2.2,2.3+.32*d,s*.42)
        vertex(6,s*.09,3.05+.32*d,s*.28)


@pytest.mark.parametrize('part,axis',list(product(range(7),range(3))))
def test_shift(part,axis):
    stock = [m for _,m in crossing()]
    fit(stock)
    stock[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(stock)


def test_drive():
    for d in np.linspace(-.25,.25,41):
        stock = [m for _,m in crossing(d)]
        fit(stock,d)
        assert stock[3].volume+stock[4].volume==pytest.approx(2.5*.8*.74)
        assert stock[4].bounds[0,0]<=-1 and stock[3].bounds[1,0]>=1
    v = stock[3].vertices
    v[v[:,1]>1.6,1] = 1.9
    with pytest.raises(AssertionError):
        fit(stock,d)
    with pytest.raises(ValueError):
        list(crossing(.26))


def test_palace():
    assert builder('zakopane_smyk') is members
    c = Counter(r for r,m in members())
    assert c['collar']==c['saddle']==c['rider']==c['sole']==95
    assert c['mast']==c['scissor']==c['blade']==190
    assert c['pipe']==427 and c['ray']==574 and c['kawara']==18240
