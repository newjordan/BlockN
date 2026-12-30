from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.mara_turn import gallery
from core.architecture.timber_monuments import builder


def fit(parts,d):
    def contact(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for i,a in enumerate(range(-4,5,2)):
        arm,pin = parts[1+i*2:3+i*2]
        for s,t in product((-1,1),repeat=2):
            for m in parts[0],arm:
                contact(m,[a+s*(.3+d),.46,5.5+t*.5])
                contact(m,[a+s*.3,1,5.5+t*.5])
                contact(m,[a+s*.09,.46,5.5+t*.09])
            for m in arm,pin:
                contact(m,[a+s*.09,1,5.5+t*.09])


@pytest.mark.parametrize('d',[.06,.12,.18])
def test_balance(d):
    parts = [m for _,m in gallery(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(10+5*(2.4*.54*(.6+d)+.25*.18**2))


@pytest.mark.parametrize('i,k',list(product(range(11),range(3))))
def test_damage(i,k):
    parts = [m for _,m in gallery()]
    parts[i].apply_translation(np.eye(3)[k]*.05)
    with pytest.raises(AssertionError):
        fit(parts,.12)


def test_tower():
    counts = Counter()
    for r,m in builder('mara_turn')():
        counts[r]+=1
        if r=='mast':
            assert m.bounds[1,1]==41.5
        if r=='yoke':
            assert m.bounds[0,1]<=41.5
    assert counts['socket']==12 and counts['tail']==counts['pin']==60
    assert counts['mast']==2 and counts['yoke']==1 and counts['lattice']==384
