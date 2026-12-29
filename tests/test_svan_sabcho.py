from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.svan_sabcho import crib
from core.architecture.timber_monuments import builder


def check(parts,w):
    for pin,(i,j,d) in zip(parts[4:],product(range(2),range(2),(-.32,.32))):
        for dx,dz in product((-w,w),repeat=2):
            x,z = (2*i-1)*21+d+dx,(2*j-1)*16+dz
            for m,heights in [(pin,(0,1.2)),(parts[2*j],(0,.32,.88,1.2)),(parts[2*i+1],(.32,.88))]:
                for y in heights:
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-9


@pytest.mark.parametrize('w',[.06,.09,.13])
def test_bridle(w):
    parts = [m for _,m in crib(21,16,w)]
    check(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4*37*1.4*1.2)


@pytest.mark.parametrize('i,k',list(product(range(12),range(3))))
def test_damage(i,k):
    parts = [m for _,m in crib(21,16)]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        check(parts,.09)


def test_bearing():
    counts = Counter()
    rails = []
    for role,m in builder('svan_sabcho')():
        counts[role] += 1
        if role in ('fork','blade'):
            rails.append(m.bounds)
    assert counts['fork']==counts['blade']==48 and counts['drift']==192
    assert counts['post']==80 and counts['ice']+counts['snow']==5760
    for a,b in zip(rails,rails[4:]):
        lap = np.minimum(a[1],b[1])-np.maximum(a[0],b[0])
        assert abs(lap[1])<1e-9 and min(lap[0],lap[2])>.64
