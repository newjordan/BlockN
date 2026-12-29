from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.torne_tahti import crown, bay, W
from core.architecture.timber_monuments import builder


def fit(parts,s):
    for key,c in zip(parts[2:],(-.25,.25)):
        for d,f,y in product((-.4,0,.4),(-1,1),(-1,0)):
            x,z = c+f*.07*(1+2*abs(d)),10+d
            corner = [x,32-.7*z+s*x+y,z]
            for m in (key,parts[int(d>0)]):
                assert np.linalg.norm(m.vertices-corner,axis=1).min()<1e-8


@pytest.mark.parametrize('i,axis',list(product(range(4),range(3))))
def test_damage(i,axis):
    parts = [m for _,m in crown(1)]
    parts[i].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,1)


@pytest.mark.parametrize('s',[-1,1])
def test_stock(s):
    parts = [m for _,m in crown(s)]
    fit(parts,s)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(21.5)
    assert parts[2].volume==pytest.approx(.14*1.4*.8)


def test_fold():
    for i in (0,1):
        for r,m in bay(i):
            x,y,z = m.vertices.T
            h = y+.7*z-(-1)**i*x
            if r=='ring' and z.min() in (5,23.5) and y.min()<26:
                assert np.sort(h)[4:]==pytest.approx([31]*4)
            if r=='deck':
                assert min(h)==pytest.approx(32)
                assert abs(x)==pytest.approx(W*z)


def test_star():
    c = Counter(r for r,m in builder('torne_tahti')())
    assert c['head']==c['heel']==24 and c['key']==48
    assert c['post']==48 and c['deck']==1056
    assert c['pine']+c['tar']+c['cap']+c['gold']-48*2-2==16272
