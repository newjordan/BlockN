from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.onomichi import comb
from core.architecture.timber_monuments import builder


def seated(parts):
    for i,m in enumerate(parts):
        for x,y,z in product((-.55,-.35,.35,.55),np.linspace(-1,0,6),(-.11,.11)):
            if i>=2 and (x<0)!=(i==2):
                continue
            if i==1 and y in (-1,0) or i>=2 and y not in (-1,0):
                continue
            if not np.any(np.all(np.isclose(m.vertices,[x,y,z]),axis=1)):
                return False
    return True


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(4))
def test_damage(index,axis):
    parts = [m for _,m in comb()]
    assert seated(parts)
    parts[index].apply_translation(.025*axis)
    assert not seated(parts)


def test_interleave():
    parts = [m for _,m in comb()]
    assert [m.euler_number for m in parts]==[-10,-6,2,2]
    assert sum(m.volume for m in parts)==pytest.approx(6*.64)
    for i in range(5):
        for m in parts[:2]:
            section = m.section([0,1,0],[0,.2*i-.9,0])
            assert len(section.discrete)==(3 if m is parts[i%2] else 1)


def test_pilgrimage():
    c = Counter()
    steps = []
    for role,m in builder('onomichi')():
        c[role]+=1
        if role=='tread':
            steps.append(m.bounds[1,1])
        if role=='pile':
            assert m.bounds[0,1]==pytest.approx(round(m.bounds[1,1]/12)*12-16)
    np.testing.assert_allclose(steps,np.arange(1,181)*.2+.2)
    assert c['dog']==30 and c['cedar']==c['cypress']==15
    assert c['spire']==3 and c['bronze']+c['patina']==1152
    assert c['kawara']==16104 and c['pile']==27
