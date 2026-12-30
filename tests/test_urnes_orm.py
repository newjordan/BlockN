from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.urnes_orm import cross, L
from core.architecture.timber_monuments import builder


def seat(parts,d):
    a,b,bolt,key = parts
    def at(m,*p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,t in product((-1,1),repeat=2):
        for m in (a,b):
            at(m,s*.32,t*.32,0)
            at(m,s*.14,t*.14,0)
        for m,w in ((a,-.26),(b,.26)):
            at(m,s*.14,t*.14,w)
            at(bolt,s*.14,t*.14,w)
        for m,h in ((bolt,.14),(key,.54)):
            at(m,s*.065,t*h,.26)
            at(m,s*.065,t*h,.44+d*t*h)


@pytest.mark.parametrize('d',[.04,.08,.12])
def test_stock(d):
    parts = [m for _,m in cross(d)]
    seat(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        (4*L*.64-.64**2)*.52+.52**2*.18+.28**2*.38+.13*.18*.8)


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in cross()]
    parts[i].apply_translation(np.eye(3)[k]*.04)
    with pytest.raises(AssertionError):
        seat(parts,.08)


def test_mast_faces():
    counts = Counter()
    for role,m in builder('urnes_orm')():
        counts[role] += 1
        if role in ('sun','moon'):
            lo,hi = m.bounds[:,2]
            assert (hi-lo)==pytest.approx(5.2)
            assert min(abs(lo-z-.4) for z in range(-36,36,6))<1e-8
    assert counts['sun']==counts['moon']==counts['bolt']==counts['tusk']==24
    assert counts['mast']==56 and counts['seat']==96 and counts['eye']==4
