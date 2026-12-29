from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.eryri_senedd import hammer, half_frame
from core.architecture.timber_monuments import builder


def fit(parts,draft):
    for key,c,s in zip(parts[2:],(7.9,8.3),(1,-1)):
        for z,y,d in product((-.45,-.25,.25,.45),(10.4,10.6),(-.08,.08)):
            point = [c+d*(1+s*draft*z),y,z]
            for m in (key,parts[1],*([parts[0]] if abs(z)==.25 else [])):
                assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-8


@pytest.mark.parametrize('draft',[0,.12,.25])
def test_stock(draft):
    parts = [m for _,m in hammer(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx((4.9+6.4)*.9+.6*.52*.5+2*.54*.16*.2)


@pytest.mark.parametrize('i,a',list(product(range(4),range(3))))
def test_damage(i,a):
    parts = [m for _,m in hammer()]
    parts[i].apply_translation(.04*np.eye(3)[a])
    with pytest.raises(AssertionError):
        fit(parts,.12)


def test_bearing():
    frame = list(half_frame())
    p = dict(frame)['pendant'].vertices
    assert np.allclose(p[p[:,1]>15,:2].sum(axis=1),24)
    arch = [m for r,m in frame if r=='arch']
    for group in (arch[:16],arch[16:]):
        for a,b in zip(group,group[1:]):
            assert len(set(map(tuple,a.vertices)) & set(map(tuple,b.vertices)))==4


def test_assembly():
    c = Counter(r for r,_ in builder('eryri_senedd')())
    assert (c['pendant'],c['tusk'],c['arch'],c['seat'],c['tread'])==(50,100,1600,630,100)
    assert sum(c[k] for k in ('silver','green','slate','blue'))==10400
