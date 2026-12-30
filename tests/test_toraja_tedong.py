from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.toraja_tedong import trophies
from core.architecture.timber_monuments import builder


def fit(parts,d):
    mast,yoke,key,left,right = parts
    def touches(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,t,u in product((-1,1),repeat=3):
        for m in mast,yoke:
            touches(m,[s*.17,t*.18+5.6,u*.38])
        for m in yoke,key:
            touches(m,[s*.09,t*.18+5.6,.38 if u<0 else .56+d*t*.18])
        touches(left if s<0 else right,[s*.46,5.6+t*.2,-.59+u*.19])


@pytest.mark.parametrize('d',[.03,.09,.16])
def test_stock(d):
    parts = [m for _,m in trophies(d)]
    fit(parts[:5],d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    # Through tenons replace bored volume; count only projections and key tails.
    expected = .76**2*16.45+13*(.92*.54*.42+.34*.36*.35+.18**2*.30)
    assert sum(m.volume for i,m in enumerate(parts) if i==0 or (i-1)%4<2)==pytest.approx(expected)


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_damage(i,k):
    parts = [m for _,m in trophies()][:5]
    parts[i].apply_translation(np.eye(3)[k]*.05)
    with pytest.raises(AssertionError):
        fit(parts,.09)


def test_crescent():
    counts = Counter()
    seats = []
    for role,m in builder('toraja_tedong')():
        counts[role]+=1
        if role=='spine':
            seats.extend(m.vertices)
        if role=='mast':
            top = m.vertices[m.vertices[:,1]==m.bounds[1,1]]
            assert all(np.linalg.norm(seats-p,axis=1).min()<1e-7 for p in top
                       if np.linalg.norm((p-m.bounds.mean(0))[[0,2]])>.5)
            assert len(top)==8
    assert counts['mast']==14 and counts['wedge']==182 and counts['ivory']==364
    assert counts['ridge']==280 and counts['rafter']==560
