from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.sekowa_soboty import forks
from core.architecture.timber_monuments import builder


def fit(parts,d):
    tie,king,*pins = parts
    def seat(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,pin in zip((-1,1),pins):
        for a,b,c in product((-1,1),repeat=3):
            for m in (tie,king):
                seat(m,[s*.35+a*.19,11.45+b*.45,c*.25])
                seat(m,[s*.35+a*.08,11.45+b*(.09+s*c*.25*d),c*.25])
            seat(pin,[s*.35+a*.08,11.45+b*(.09+s*c*.77*d),c*.77])


@pytest.mark.parametrize('d',[.02,.04,.07])
def test_stock(d):
    parts = [m for _,m in forks(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    expected = 20*.9*.96+1.3*.72*12.1+2*(.38*.5*.22+.16*.18*.58)
    assert sum(m.volume for m in parts)==pytest.approx(expected)


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in forks()]
    parts[i].apply_translation(np.eye(3)[k]*.05)
    with pytest.raises(AssertionError):
        fit(parts,.04)


def test_procession():
    counts = Counter()
    stations = []
    for r,m in builder('sekowa_soboty')():
        counts[r]+=1
        if r=='king':
            stations.append(m.bounds.mean(0)[2])
            assert m.bounds[1,1]==24
    np.testing.assert_allclose(stations,np.arange(-30,31,3))
    assert counts['tie']==21 and counts['pin']==42
    assert counts['principal']==counts['arcade']==counts['lean']==42
    assert counts['kawara']>14000 and counts['bench']==88
