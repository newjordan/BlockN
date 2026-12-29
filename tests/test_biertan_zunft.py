from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.biertan_zunft import seat
from core.architecture.timber_monuments import builder


def fit(parts,draft):
    tie,king,key = parts
    def contact(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for x,z in product((-.5,.5),(-.85,-.55,.55,.85)):
        for m in (king,tie):
            contact(m,(x,.68,z))
            contact(m,(x,.94,z))
    for x,z in product((-.24,.24),(-.18,.18)):
        for m in (key,king):
            contact(m,(x,-.32+draft*x,z))
            contact(m,(x,0,z))
        contact(tie,(x,0,z))


@pytest.mark.parametrize('draft',[.04,.1,.18])
def test_beds(draft):
    parts = [m for _,m in seat(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        12*.94+2*.7+1.1*5.7+2*.48*.72+(1.82-.48)*.36*.32)


@pytest.mark.parametrize('i,k',list(product(range(3),range(3))))
def test_damage(i,k):
    parts = [m for _,m in seat()]
    parts[i].apply_translation(.05*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.1)


def test_ring():
    counts = Counter()
    crowns,feet = [],[]
    for role,m in builder('biertan_zunft')():
        counts[role] += 1
        if role in ('bronze','pendant'):
            p = m.bounds.mean(0)
            p[1] = m.bounds[int(role=='bronze'),1]
            (crowns if role=='bronze' else feet).append(p)
    assert counts['tie']==counts['key']==len(crowns)==len(feet)==44
    assert counts['clay']+counts['oxide']+counts['rose']==17280
    assert counts['slate']==5*4*(19+4*7)
    np.testing.assert_allclose(crowns,feet,atol=1e-7)
    np.testing.assert_allclose(np.abs(crowns).max(1),40)
