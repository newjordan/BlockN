from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.mamasa_langi import fork, height
from core.architecture.timber_monuments import builder


def fit(parts,draft):
    for m,xs in zip(parts,[(.32,.64),(.32,),(.32,.64,.98)]):
        for a,s,z in product(xs,(-1,1),(-.18,.18)):
            x = a*s
            for y in (.32,.72+draft*x):
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('draft',[.04,.09,.14])
def test_bridle(draft):
    parts = [m for _,m in fork(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.28+.64*1.08*4+.68*.4*.36)


@pytest.mark.parametrize('i,k',list(product(range(3),repeat=2)))
def test_damage(i,k):
    parts = [m for _,m in fork()]
    parts[i].apply_translation(.05*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.09)


def test_circle():
    counts = Counter()
    for role,m in builder('mamasa_langi')():
        counts[role] += 1
        if role=='uru':
            assert m.bounds[0,1]==pytest.approx(.5)
        if role=='spine' and counts[role]<=11:
            _,y,z = m.vertices.T
            assert (y-height(z-50)).min()==pytest.approx(0)
            assert (y-height(z-50)).max()==pytest.approx(1.08)
    assert counts['uru']==counts['wedge']==108
    assert counts['spine']==132
    assert counts['rib']==6336
    assert counts['tread']==192
