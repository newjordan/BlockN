from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.punakha_dochey import tusk
from core.architecture.timber_monuments import builder


def seat(parts,d):
    jamb,arm,key = parts
    def corner(m,*p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,t in product((-1,1),repeat=2):
        for z in (-.38,.38):
            for m in (jamb,arm):
                corner(m,s*.18,t*.24,z)
        for m,h in [(arm,.24),(key,.7)]:
            corner(m,s*.09,t*h,.38)
            corner(m,s*.09,t*h,.64+d*t*h)


@pytest.mark.parametrize('d',[.06,.12,.18])
def test_stock(d):
    parts = [m for _,m in tusk(d)]
    seat(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        .8*.76*5 + .58*.8*1.82 + .36*.48*.62 + .18*.26*(1.4-.48))


@pytest.mark.parametrize('i,k',list(product(range(3),range(3))))
def test_damage(i,k):
    parts = [m for _,m in tusk()]
    parts[i].apply_translation(np.eye(3)[k]*.04)
    with pytest.raises(AssertionError):
        seat(parts,.12)


def test_courts():
    counts = Counter(role for role,_ in builder('punakha_dochey')())
    assert counts['jamb']==counts['pine']==counts['tusk']==256
    assert counts['shelf']==128 and counts['ochre']==128*18
    assert counts['tread']==50 and counts['rafter']==4*(246+102)
