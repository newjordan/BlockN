from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.gondar_mahlet import scarf,T
from core.architecture.timber_monuments import builder


def seat(parts,r,d):
    for s,t in product((-1,1),repeat=2):
        for m,ys in zip(parts,[(.46,.56),(.34,.46),(.34,.46,.56)]):
            for y in ys:
                p = [s*(.12+t*.4*d),7+y,r+t*.4]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('r,d',[(8,.01),(16,.045),(32,.08)])
def test_stock(r,d):
    parts = [m for _,m in scarf(r,7,d)]
    seat(parts,r,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(2*r*T*.8*.8+.42*.24*.22)


@pytest.mark.parametrize('i,k',list(product(range(3),repeat=2)))
def test_damage(i,k):
    parts = [m for _,m in scarf(16,7)]
    parts[i].apply_translation(np.eye(3)[k]*.05)
    with pytest.raises(AssertionError):
        seat(parts,16,.045)


def test_rings():
    counts = Counter()
    ends = []
    for role,m in builder('gondar_mahlet')():
        counts[role]+=1
        if role in ('sail','sole'):
            v = m.vertices
            ends.append(v)
    for i in range(128):
        a,b = ends[2*i],ends[(2*i+9)%256]
        assert (np.linalg.norm(a[:,None]-b,axis=2)<1e-7).sum()==12
    assert counts['draw']==128 and counts['rib']==384 and counts['mast']==129
