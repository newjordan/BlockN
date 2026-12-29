from collections import Counter
from itertools import product
from math import cos, sin
import numpy as np
import pytest
from core.architecture.paijanne_sointu import rib, panel, STEP
from core.architecture.timber_monuments import builder


def fit(parts,w):
    def contact(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for m in parts['nose'],parts['heel']:
        for (x,y),z in product([(28,.7),(29,.7),(29,1),(31,1),(31,.7),(32,.7)],[-.36,.36]):
            contact(m,[x,y,z])
    for role,c,s in [('ash',47,-1),('birch',49,1)]:
        for name,d in [('heel',.36),('shoe',.8),(role,1.13)]:
            for z,y,a in product([-d,d],[.56,1.44],[-w,w]):
                contact(parts[name],[c+a+s*(.33*(y-1)+.24*a*z),y,z])


@pytest.mark.parametrize('w',[.15,.22,.29])
def test_stock(w):
    parts = dict(rib(w))
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts.values())
    assert sum(m.volume for m in parts.values())==pytest.approx(34*2*.72+4*3*1.6+2*2*w*.88*.66)


@pytest.mark.parametrize('role,d',list(product(dict(rib()),range(3))))
def test_damage(role,d):
    parts = dict(rib())
    parts[role].apply_translation(np.eye(3)[d]*.1)
    with pytest.raises(AssertionError):
        fit(parts,.22)


def test_fold():
    c,s = cos(STEP),sin(STEP)
    for i in range(31):
        v = panel(11,51,2,.21,i+1).vertices
        u = panel(11,51,2,.21,i).vertices
        for p in v[v[:,2]<0]@np.array([[c,0,s],[0,1,0],[-s,0,c]]):
            assert np.linalg.norm(u-p,axis=1).min()<1e-8


def test_fan():
    c = Counter(r for r,m in builder('paijanne_sointu')())
    assert all(c[k]==33 for k in dict(rib()))
    assert c['seat']==672 and c['mouth']==288 and c['seam']+c['copper']==5120
