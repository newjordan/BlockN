from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.cantho_be import rib
from core.architecture.timber_monuments import builder


def fit(parts,p):
    floor = parts[0]
    for s,side,pin in [(-1,*parts[1:3]),(1,*parts[3:])]:
        np.testing.assert_allclose(pin.bounds,[[-.26,.2-p,s*2.8-p],[.26,.2+p,s*2.8+p]])
        for stock,x in ((floor,-.2),(side,.2)):
            for a,b,c in product([0,x],[.2-p,.2+p],[s*2.8-p,s*2.8+p]):
                assert np.linalg.norm(stock.vertices-[a,b,c],axis=1).min()<1e-9


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_damage(i,d):
    parts = [m for _,m in rib()]
    parts[i].apply_translation(np.eye(3)[d]*.03)
    with pytest.raises(AssertionError):
        fit(parts,.06)


@pytest.mark.parametrize('p',[.04,.06,.09])
def test_lap(p):
    parts = [m for _,m in rib(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(6*.4*.4+2*1.6*.4*.4+2*.12*(2*p)**2)


def test_market():
    c = Counter(r for r,m in builder('cantho_be')())
    assert c['peg']==390 and c['floor']==195 and c['pole']==15
    assert c['mango']==c['lime']==c['dragon']==1015
    assert c['arch']==1134 and c['batten']==8640 and c['gangway']==30
