from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.antananarivo_diabe import fork, house
from core.architecture.timber_monuments import builder


def fit(parts,draft):
    for s,key in zip((-1,1),parts[2:]):
        for x,d,h in product((-.8,-.4,.4,.8),(.2,.44),(0,1)):
            p = [x,.35+h*(.3+s*x*draft),s*d]
            for m in [key,parts[0]]+([parts[1]] if abs(x)==.4 else []):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('draft',[.02,.06,.1])
def test_draw(draft):
    parts = [m for _,m in fork(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = 1.6*2*1.2+.8*1.3*1.2+.8*4+2*.6*.24*.3
    assert sum(m.volume for m in parts)==pytest.approx(stock)


@pytest.mark.parametrize('part,axis',list(product(range(4),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in fork()]
    parts[part].apply_translation(np.eye(3)[axis]*.05)
    with pytest.raises(AssertionError):
        fit(parts,.06)


def test_ridge_line():
    bearings = [m.bounds for r,m in house() if r=='ridge']
    assert len(bearings)==7
    for a,b in zip(bearings,bearings[1:]):
        assert a[1,2]==b[0,2]


def test_stair():
    c = Counter(r for r,_ in builder('antananarivo_diabe')())
    assert c['rose']==c['moon']==c['sun']==49
    assert c['step']==60 and c['horn']==28
    assert sum(c[r] for r in ('rush','reed','straw'))==19600
