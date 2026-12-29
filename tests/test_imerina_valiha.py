from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.imerina_valiha import fork
from core.architecture.timber_monuments import builder


def fit(parts,p):
    for i,(_,m) in enumerate(parts):
        for d in ((-.2,.2) if i<3 else ((-.2,.2)[i-3],)):
            ends = (-.54+i*.36,-.18+i*.36) if i<3 else (-.83,.83)
            for a,b,z in product((-p,p),(-p,p),ends):
                corner = [a-b,22+1.5*(2*d+a+b),z]
                assert np.linalg.norm(m.vertices-corner,axis=1).min()<1e-8


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_shift(i,d):
    parts = list(fork())
    parts[i][1].apply_translation(np.eye(3)[d]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.075)


@pytest.mark.parametrize('p',[.05,.075,.1])
def test_stock(p):
    parts = list(fork(p))
    fit(parts,p)
    for i,(_,m) in enumerate(parts):
        assert m.is_volume and m.body_count==1
        stock = .96*(.96 if i==1 else 11.25)
        assert m.volume==pytest.approx(3*((stock-8*p*p)*.36 if i<3 else 4*p*p*1.66))
        if i in (0,2):
            assert m.bounds[0,1]==pytest.approx(10)


def test_court():
    c = Counter(r for r,m in builder('imerina_valiha')())
    assert c['drift']==16 and c['bamboo']==88 and c['rafter']==c['seat']==72
    assert sum(c[r] for r in ('honey','straw','rust'))==24576+5
