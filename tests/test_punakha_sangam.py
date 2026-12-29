from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.punakha_sangam import crib, arm
from core.architecture.timber_monuments import builder


def fit(parts,draft):
    def seat(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for z,s in product([49.7,50.3],[-1,1]):
        for i,m in enumerate(parts[:8]):
            for j in (i,i+1):
                seat(m,[s*.21,(j-8)*.8,z])
        for m in parts[8:]:
            for y in (0,.32+draft*(z-50)):
                seat(m,[s*.1,y,z])


@pytest.mark.parametrize('d',[.05,.12,.2])
def test_stock(d):
    parts = [m for _,m in crib(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        sum(.96*.8*(16+2*i) for i in range(8))+.96*.4*1.16+.42*.6*.65+.2*1.2*.32)


@pytest.mark.parametrize('i,a',list(product(range(10),range(3))))
def test_damage(i,a):
    parts = [m for _,m in crib()]
    parts[i].apply_translation(.04*np.eye(3)[a])
    with pytest.raises(AssertionError):
        fit(parts,.12)


def test_bearing():
    stock = [(r,m.bounds) for r,m in arm() if r in ('span','amber','ballast')]
    for r,b in stock:
        if r=='span':
            leaf, = [c for t,c in stock if t=='amber' and c[1,1]==pytest.approx(b[0,1])
                     and c[0,0]<b[0,0]<b[1,0]<c[1,0]]
            assert b[1,2]-leaf[0,2]==2
            assert b[0,2]==11


def test_crossing():
    counts = Counter(r for r,_ in builder('punakha_sangam')())
    assert counts['clamp']==counts['tusk']==counts['span']==27
    assert counts['ballast']==counts['pine']+counts['amber']==216
    assert counts['mast']==12 and counts['slate']+counts['blue']==9984
