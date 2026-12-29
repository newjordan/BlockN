from collections import Counter
from itertools import product
from math import sin, cos
import numpy as np
import pytest
from core.architecture.chiloe_costilla import rib, STEP
from core.architecture.timber_monuments import builder


def register(parts):
    for n,seam in enumerate((-24,0,24)):
        for t,i in enumerate((seam-3,seam+2)):
            pin = parts[4+2*n+t]
            for k in range(5):
                wood = parts[n+k%2]
                for a,r,z in product([i,i+1],[8.28,8.52],[k*.16-.4,k*.16-.24]):
                    p = [r*sin(a*STEP),10+r*cos(a*STEP),z]
                    for m in (wood,pin):
                        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9


@pytest.mark.parametrize('i,d',list(product(range(10),range(3))))
def test_damage(i,d):
    parts = [m for _,m in rib()]
    parts[i].apply_translation(np.eye(3)[d]*.04)
    with pytest.raises(AssertionError):
        register(parts)


def test_scarfs():
    parts = [m for _,m in rib()]
    register(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    area = 48*sin(STEP)*(8.8**2-8**2)
    ends = 6*.36*.5*sin(STEP)*(8.52**2-8.28**2)
    assert sum(m.volume for m in parts)==pytest.approx(area*.8+ends)


def test_church():
    counts = Counter()
    for role,m in builder('chiloe_costilla')():
        counts[role]+=1
        if role in ('bow','keel'):
            assert m.bounds[0,1]>=10-1e-9
        m.apply_translation(-m.vertices[0].copy())
    assert counts['peg']==150 and counts['bow']==counts['keel']==50
    assert counts['rail']==1500 and counts['seat']==60
