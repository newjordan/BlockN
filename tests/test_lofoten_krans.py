from collections import Counter
from itertools import product
from math import cos, sin
import numpy as np
import pytest
from core.architecture.lofoten_krans import shears, sector, STEP
from core.architecture.timber_monuments import builder


def fit(parts,w):
    for m,levels in zip(parts,[(-.5,0),(0,.5),(-.91,.91)]):
        for z,a,b in product(levels,(-1,1),(-1,1)):
            t = w*(1+.25*z)
            p = [(a+b)*t/2,(b-a)*t/.8,z]
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('w',[.15,.22,.28])
def test_lapped_stock(w):
    parts = [m for _,m in shears(w=w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    def drift(h):
        return 8*w*w/.8*(h+h**3/48)
    assert parts[2].volume==pytest.approx(drift(.91))
    assert sum(m.volume for m in parts[:2])==pytest.approx(2*35*1.3-1.3**2/.8-drift(.5))


@pytest.mark.parametrize('i,d',list(product(range(3),range(3))))
def test_damage(i,d):
    parts = [m for _,m in shears()]
    parts[i].apply_translation(np.eye(3)[d]*.1)
    with pytest.raises(AssertionError):
        fit(parts,.22)


def test_miters():
    v = sector(16,16.25,-.25,.25).vertices
    c,s = cos(STEP),sin(STEP)
    for p in v[v[:,2]<0]@np.array([[c,0,s],[0,1,0],[-s,0,c]]):
        assert np.linalg.norm(v-p,axis=1).min()<1e-8


def test_harbour():
    c = Counter(r for r,m in builder('lofoten_krans')())
    assert c['pine']==c['heart']==c['drift']==31 and c['pile']==155
    assert c['spar']==660 and c['ridge']==30 and c['board']+c['amber']==3360
    assert c['cod']==c['tail']==2*c['twine']>7000
