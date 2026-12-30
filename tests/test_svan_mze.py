from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.svan_mze import crib
from core.architecture.timber_monuments import builder


def seat(parts,r,w):
    for i,s in enumerate((-1,1)):
        for j,t in enumerate((-1,1)):
            bed,cap,pin = parts[4*j],parts[4*i+1],parts[4*i+2+j]
            for u,d in product((-1,1),(-.23,0,.23)):
                x,z = s*r+u*(w+.4*abs(d)),t*r+d
                for m,ys in [(bed,(0,.36)),(cap,(.36,.72)),(pin,(0,.72))]:
                    for y in ys:
                        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('r,w',[(2,.07),(6,.105),(10,.14)])
def test_crib(r,w):
    parts = [m for _,m in crib(r,w)]
    seat(parts,r,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(8*r*1.1*.72)


@pytest.mark.parametrize('i,k',list(product(range(8),range(3))))
def test_damage(i,k):
    parts = [m for _,m in crib(6)]
    parts[i].apply_translation(np.eye(3)[k]*.04)
    with pytest.raises(AssertionError):
        seat(parts,6,.105)


def test_corbelling():
    counts = Counter()
    courses = []
    for role,m in builder('svan_mze')():
        counts[role] += 1
        if role=='bed':
            courses.append(m.bounds)
    for a,b in zip(courses[:32:2],courses[2:34:2]):
        assert a[1,1]==pytest.approx(b[0,1])
        assert a[1,2]-b[0,2]==pytest.approx(.6*1.25)
    assert counts['butterfly']==476 and counts['mast']==140 and counts['bench']==140
