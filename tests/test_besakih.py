from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.besakih import fork
from core.architecture.timber_monuments import builder


def fit(parts):
    mast,tie,pin,ridge,key = parts
    for side,(rail,peg) in enumerate(((tie,pin),(ridge,key))):
        for m,ends in ((mast,(-.5,.5)),(rail,(-.2,.2)),(peg,(-.5,.65))):
            for x,h,z in product((-.08,.08),(.22,.38),ends):
                p = [-z,h+.6,x] if side else [x,h,z]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('idx,axis',product(range(5),range(3)))
def test_damage(idx,axis):
    parts = [m for _,m in fork()]
    parts[idx].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in fork()]
    fit(parts)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(3.2+2*(2.1*.4*.6+.28**2*.18+.16**2*.15))


def test_terraces():
    c = Counter(r for r,_ in builder('besakih')())
    assert c['fork']==c['tie']==c['ridge']==53
    assert c['peg']==106 and c['step']==60 and c['spire']==7
    assert c['rib']==sum(c[k] for k in ('ijuk','reed','fibre'))
