from collections import Counter
from itertools import product
from math import pi, sin
import numpy as np
import pytest
from core.architecture.chiloe_minga import springer, crossing, FACETS
from core.architecture.timber_monuments import builder


def fit(parts,d):
    cap,heel,key,left,right = parts
    assert np.allclose(cap.bounds,[[-1,10,-.65],[1,11,.65]])
    x,y,z = heel.vertices.T
    assert np.allclose([x.min(),x.max(),y.max(),z.min(),z.max()],[-.4,.4,12,-.2,.2])
    assert np.allclose(abs(x[(y==11)&(abs(x)<.3)&(abs(x)>.15)]),.21)
    lip = (y>9.5)&(y<10)&(abs(x)<.2)
    assert lip.sum()==4 and np.allclose(abs(x[lip]),.13)
    assert np.allclose(y[lip],9.72+d*z[lip])
    x,y,z = key.vertices.T
    assert np.allclose(abs(x),.13) and np.allclose(abs(z),.87)
    assert np.allclose(y,np.where(y>9.9,10,9.72+d*z))
    for m,a in zip((left,right),(-.85,.45)):
        assert np.allclose(m.bounds,[[a,0,-.48],[a+.4,10,.48]])


@pytest.mark.parametrize('d',[.03,.07,.14])
def test_tusk(d):
    parts = [m for _,m in springer(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    cap,heel,key = parts[:3]
    assert cap.volume==pytest.approx(2.6-.42*.4)
    assert heel.volume==pytest.approx(.8*.4+.42*.4*1.6-.26*.4*.28)
    assert key.volume==pytest.approx(.26*1.74*.28)


@pytest.mark.parametrize('i,axis',list(product(range(5),range(3))))
def test_displaced(i,axis):
    parts = [m for _,m in springer()]
    parts[i].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.07)


@pytest.mark.parametrize('w',[.08,.12,.17])
def test_rebates(w):
    last = None
    for n in range(FACETS):
        rib,stringer = [m for _,m in crossing(n,w)]
        def area(a):
            return (9.8**2-9**2)*sin(a*pi/FACETS)/2
        assert rib.volume+stringer.volume==pytest.approx(.8*area(.5-w)+4*area(2*w))
        def shared(a,b):
            return (np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)<1e-7).sum()
        assert shared(rib,stringer)>=4
        if last is not None:
            assert shared(last,rib)==6
        last = rib


def test_nave():
    counts = Counter(role for role,_ in builder('chiloe_minga')())
    assert counts['rib']==counts['stringer']==432
    assert counts['heel']==counts['tusk']==36 and counts['flame']==60
