from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.tana_debr import crown, T
from core.architecture.timber_monuments import builder


def fit(parts,w):
    ring,beam,peg = parts
    for x,z in product((5.7-w,5.7+w),(-w,w)):
        for m,levels in [(peg,(0,1.4)),(ring,(0,.35,1.05,1.4)),(beam,(.35,1.05))]:
            for h in levels:
                p = [x,24-.6*(x-6.4)+h,z]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9


@pytest.mark.parametrize('w',[.05,.09,.12])
def test_crown(w):
    parts = [m for _,m in crown(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = T*(6.4**2-25)*1.4 + .2*.28*.7 + 25.6*.52*1.24
    assert sum(m.volume for m in parts)==pytest.approx(stock)


@pytest.mark.parametrize('i,k',list(product(range(3),repeat=2)))
def test_damage(i,k):
    parts = [m for _,m in crown()]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.09)


def test_closed_mitres():
    counts = Counter()
    rings = []
    for role,m in builder('tana_debr')():
        counts[role] += 1
        if role=='ring':
            rings.append(m.vertices)
    assert counts['ring']==counts['drift']==counts['principal']==48
    assert counts['post']==192 and sum(counts[k] for k in ('straw','reed','honey'))==15360+48*11
    for a,b in zip(rings,rings[1:]+rings[:1]):
        d = np.linalg.norm(a[:,None]-b,axis=2)
        assert (d<1e-8).sum()==16
