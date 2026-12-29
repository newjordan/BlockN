from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.ladakh_cham import capital, ARMS
from core.architecture.timber_monuments import builder


def fit(parts,d):
    def corner(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for i,leaf in enumerate(parts[1:4]):
        for p in product((-.21,.21),(3.8+.4*i,4.2+.4*i),(-.18,.18)):
            corner(parts[0],p)
            corner(leaf,p)
    for x,y in product((-d,d),(4.8-d,4.8+d)):
        for s in (-1,1):
            corner(parts[0],[x,y,s*.18])
            corner(parts[3],[x,y,s*.18])
            corner(parts[3],[x,y,s*.38])
            corner(parts[4],[x,y,s*.58])


@pytest.mark.parametrize('d',[.05,.08,.11])
def test_stock(d):
    parts = [m for _,m in capital(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[0,0,0,-4,2]
    stock = .76**2*3.8+.4*(2*d)**2
    for n in range(3):
        heights = [.1,.1,.2] if n<2 else [.2-d,2*d,.2-d]
        stock += sum(1.52*(.54+.42*n+.17*j)*h for j,h in enumerate(heights))
    assert sum(m.volume for m in parts)==pytest.approx(stock)


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_damage(i,k):
    parts = [m for _,m in capital()]
    parts[i].apply_translation(.06*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.08)


def test_court():
    c = Counter(r for r,m in builder('ladakh_cham')())
    assert all(c[r]==336 for r in ('poplar',*ARMS,'drift'))
    assert c['joist']==c['snow']==2688
    assert c['bench']==1368 and c['tread']==125
