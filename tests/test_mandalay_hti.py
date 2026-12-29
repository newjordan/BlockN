from collections import Counter
from itertools import product
from math import pi, tan
import numpy as np
import pytest
from core.architecture.mandalay_hti import collar, turn
from core.architecture.timber_monuments import builder


def seat(parts,draft):
    band,spoke,key = parts
    for x,y,z in product((-.18,.18),(-.2,.2),(1.1,2.1)):
        for m in (band,spoke):
            assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for m,h in ((band,.45),(spoke,.2)):
        for x,y in product((-.09,.09),(-h,h)):
            for z in (1.5,1.72+draft*y):
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for x,y in product((-.09,.09),(-.68,.68)):
        for z in (1.5,1.72+draft*y):
            assert np.linalg.norm(key.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('d',[.03,.06,.09])
def test_band(d):
    parts = [m for _,m in collar(d)]
    seat(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = (2.1**2-1.1**2)*tan(pi/8)*.9
    assert sum(m.volume for m in parts)==pytest.approx(stock+.35*.36*.4+.46*.18*.22)
    neighbor = next(turn(collar(d),pi/4))[1]
    for z,y in product((1.1,2.1),(-.45,.45)):
        for m in (parts[0],neighbor):
            assert np.linalg.norm(m.vertices-[-z*tan(pi/8),y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('i,k',list(product(range(3),repeat=2)))
def test_damage(i,k):
    parts = [m for _,m in collar()]
    parts[i].apply_translation(.05*np.eye(3)[k])
    with pytest.raises(AssertionError):
        seat(parts,.06)


def test_procession():
    counts,levels = Counter(),Counter()
    for role,m in builder('mandalay_hti')():
        counts[role] += 1
        if role=='drift':
            x,y,z = m.bounds.mean(0)
            levels[round(y,4)] += 1
            assert np.hypot(x-40*round(x/40),z)==pytest.approx(1.61,abs=.021)
    assert levels=={18.5+5.5*i:24 if i<3 else 8 for i in range(7)}
    assert counts['hip']==counts['spoke']==counts['band']==104
    assert counts['tread']==192 and counts['bell']==432
