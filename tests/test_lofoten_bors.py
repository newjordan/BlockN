from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.lofoten_bors import scarf
from core.architecture.timber_monuments import builder


def fit(parts,draft):
    def contact(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    cap,heel,key = parts
    for s,t in product((-1,1),repeat=2):
        for part,y in ((cap,.32),(heel,-.32)):
            for h in (0,y):
                p = (s*.09,h,t*(.11+h*draft))
                contact(part,p)
                contact(key,p)
            for z in (.3,.52):
                contact(part,(s*.28,t*(-.14),t*z))


@pytest.mark.parametrize('draft',[.02,.05,.1])
def test_stops(draft):
    parts = [m for _,m in scarf(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:2])==pytest.approx(.64*(4*.56-.18*.22))
    assert parts[2].volume==pytest.approx(.96*.18*(.22+.04*draft))


@pytest.mark.parametrize('i,k',list(product(range(3),repeat=2)))
def test_damage(i,k):
    parts = [m for _,m in scarf()]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.05)


def test_waterfront():
    counts = Counter()
    ridges = {}
    for role,m in builder('lofoten_bors')():
        counts[role] += 1
        if role=='king':
            ridges[round(m.centroid[0])] = m.bounds[1,1]
        if role=='heel':
            assert m.bounds[0,1]==pytest.approx(9)
            assert m.bounds[0,2]%4==0
    assert ridges=={14*i:34-4*abs(i) for i in range(-4,5)}
    assert counts['key']==counts['heel']==counts['cap']==63
    assert counts['cod']==7056
    assert counts['snow']+counts['frost']==23328
