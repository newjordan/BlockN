from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.tongyeong_jin import fan
from core.architecture.timber_monuments import builder


def check(parts,w):
    for i,j in product(range(3),repeat=2):
        for a,b in product((-w,w),repeat=2):
            for k in (2*i,2*j+1):
                corner = [(i-1)*.84+a,.28,(j-1)*.84+b]
                assert np.linalg.norm(parts[k][1].vertices-corner,axis=1).min()<1e-9


@pytest.mark.parametrize('k,d',list(product(range(6),range(3))))
def test_damage(k,d):
    parts = list(fan())
    parts[k][1].apply_translation(np.eye(3)[d]*.06)
    with pytest.raises(AssertionError):
        check(parts,.14)


@pytest.mark.parametrize('w',[.1,.14,.17])
def test_nine_crossings(w):
    parts = list(fan(w))
    check(parts,w)
    for _,m in parts:
        assert m.is_volume and m.body_count==1
        assert m.volume==pytest.approx(2*w*(2.64*.56-6*w*.28))


def test_muster():
    c = Counter()
    masts = set()
    for role,m in builder('tongyeong_jin')():
        c[role] += 1
        if role=='mast':
            masts.add(tuple(m.bounds.mean(0)[[0,2]].round(4)))
    assert len(masts)==68
    assert c['arm']==c['tongue']==180 and c['ochre']==540
    assert c['mast']==68 and c['seat']==4*12*(19+15+11)
    assert c['kawara']==48*(34*24+11*42)
