from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.aotearoa_tai import crown, hall
from core.architecture.timber_monuments import builder


def check(parts):
    def corners(m,x,y,z):
        for p in product(x,y,z):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9
    for s,rib,loop in [(-1,*parts[1:3]),(1,*parts[3:])]:
        for wood in (parts[0],rib):
            corners(wood,[s*.2,s*.6],[.3,.7],[-.18,.18])
        for m in (rib,loop):
            corners(m,[s*.32,s*.44],[.44,.52],[-.18,.18])
        for m in (parts[0],loop):
            corners(m,[s*.32,s*.44],[1],[-.26,.26])


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_damage(i,d):
    parts = [m for _,m in crown()]
    parts[i].apply_translation(np.eye(3)[d]*.03)
    with pytest.raises(AssertionError):
        check(parts)


def test_cuts():
    parts = [m for _,m in crown()]
    check(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    tongue = .4*.4*.36
    assert parts[0].volume==pytest.approx(2.4-2*tongue-4*.12*.08*.7)
    for rib,loop in (parts[1:3],parts[3:]):
        assert rib.volume==pytest.approx(11.4*.6**2+ tongue-.12*.08*.36)
        assert loop.volume==pytest.approx(.12*(.64*.52-.48*.36))
        assert loop.euler_number==0


def test_seats():
    for role,m in hall():
        x,y,z = m.vertices.T
        h = y+.55*(abs(x)-.6)
        if role=='rib':
            assert min(h[abs(x)>=.6])==pytest.approx(12.2)
        if role=='sill' and max(y)>6.4:
            assert max(h)==pytest.approx(12.2)
        if role=='runner':
            assert max(h)==pytest.approx(12.8)


def test_ground():
    counts = Counter(r for r,m in builder('aotearoa_tai')())
    assert counts['rib']==counts['flax']==144
    assert counts['spine']==72 and counts['runner']==1518
    assert sum(counts[r] for r in ['reed','rush','gold'])==13536
