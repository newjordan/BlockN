from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.valassko import truss, pitch
from core.architecture.timber_monuments import builder


def fit(parts):
    tie = parts[0]
    for x,(queen,heel,hare) in zip((-4,4),(parts[1:4],parts[4:7])):
        def contact(m,p):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
        for dx,y,z in product((-.2,.2),(10,10.8),(-.2,.2)):
            for m in (tie,queen):
                contact(m,[x+dx,y,z])
        for dx,z in product((-.12,.12),(-.5,.5)):
            for m in (heel,hare):
                contact(m,[x+dx,9.82+.16*z,z])
            contact(heel,[x+dx,9.64,z])
            contact(hare,[x+dx,10,z])
        for dx,z in product((-.12,.12),(-.2,.2)):
            for h in (9.64,10):
                contact(queen,[x+dx,h,z])
        for dx in (-.36,.36):
            contact(queen,[x+dx,pitch(abs(x+dx))-.5,.36])
    assert np.allclose(parts[-1].bounds,[[-3.64,17.5,-.3],[3.64,18.3,.3]])


@pytest.mark.parametrize('idx,axis',list(product(range(8),range(3))))
def test_damage(idx,axis):
    parts = [m for _,m in truss()]
    parts[idx].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in truss()]
    fit(parts)
    assert all(m.is_volume for m in parts)
    # Integrate each linear facet separately across the pitch break.
    height = (pitch(3.64)+2*pitch(4)+pitch(4.36))/4-.5-10.8
    assert sum(m.volume for m in parts)==pytest.approx(
        20.5*.8**2+2*(.4**2*.58+.24*.36*.6+.72**2*height)+7.28*.8*.6)


def test_nave():
    c = Counter(r for r,_ in builder('valassko')())
    assert c['queen']==c['heel']==c['hare']==34
    assert c['principal']==68 and c['tie']==17 and c['pew']==152
    assert c['ash']+c['slate']+c['smoke']==11872
