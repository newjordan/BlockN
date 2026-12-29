from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.essaouira_thuya import comb
from core.architecture.timber_monuments import builder


def fit(parts,flare):
    for a,arm in zip((-1.25,1.25),parts):
        for s,z,y in product((-1,1),(22.6,23.4),(0,.36)):
            p = [a+s*(.16+(flare if y else 0)),y,z]
            for m in (arm,parts[2]):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('flare',[.04,.08,.12])
def test_tails(flare):
    parts = [m for _,m in comb(flare)]
    fit(parts,flare)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(2*.72*.64*11+5*.66*.8)
    assert parts[0].volume==pytest.approx(.72*.64*11+.36*.8*(.32+flare))


@pytest.mark.parametrize('i,k',list(product(range(3),repeat=2)))
def test_damage(i,k):
    parts = [m for _,m in comb()]
    parts[i].apply_translation(.05*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.08)


def test_galleries():
    counts = Counter()
    levels = Counter()
    for role,m in builder('essaouira_thuya')():
        counts[role] += 1
        if role=='thuya':
            lo,hi = m.bounds[:,1]
            assert hi-lo==pytest.approx(1)
            levels[round(lo+.64,5)] += 1
    assert levels=={5:72,10:72,15:72,20:72}
    assert counts['comb']==144
    assert counts['tread']==576
    assert counts['board']==2880
