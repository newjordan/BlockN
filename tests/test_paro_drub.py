from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.paro_drub import pack, gallery
from core.architecture.timber_monuments import builder


def fit(parts):
    for i,m in enumerate(parts[:3]):
        for x,y,z in product((-.12,.12),(-1.2+.4*i,-.8+.4*i),(-1.55,-1.25,4.05,4.35)):
            point = [x*(1+.32*y),y,z]
            assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-9
            key = parts[3+int(z>0)]
            ends = key.vertices[np.isclose(key.vertices[:,2],z)]
            assert len(ends)==4
            a,b = sorted(ends[ends[:,0]*x>0],key=lambda p:p[1])
            assert np.allclose(a+(b-a)*(y-a[1])/(b[1]-a[1]),point)


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_damage(i,d):
    parts = [m for _,m in pack()]
    parts[i].apply_translation(.05*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in pack()]
    fit(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(27*.6*.4+2*.24*.3*.25*(1-.32*1.325))


def test_bearings():
    stock = list(gallery())
    for r,m in stock:
        if r=='post':
            lo,hi = m.bounds[:,::2]
            for kind,y in [('heel',-1.2),('reach',0)]:
                assert any(k==kind and np.all(b.bounds[0,::2]<=lo) and np.all(b.bounds[1,::2]>=hi)
                           and np.isclose(b.bounds[int(kind=='reach'),1],y) for k,b in stock)


def test_precinct():
    c = Counter(k for k,_ in builder('paro_drub')())
    assert c['heel']==c['step']==c['reach']==270
    assert c['blade']==540 and c['post']==666
    assert c['copper']+c['verdigris']+c['gilt']==21504
