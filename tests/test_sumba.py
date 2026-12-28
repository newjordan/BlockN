from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.sumba import core
from core.architecture.timber_monuments import builder


def seated(parts):
    for n,(x,z) in enumerate(product((-2.5,2.5),repeat=2)):
        post,lower,upper = parts[3*n:3*n+3]
        for high,key,tie in [(False,lower,parts[12+2*(z>0)]),(True,upper,parts[13+2*(x>0)])]:
            for mesh,ends in [(post,[-.5,-.2,.2,.5]),(key,[-.7,.7]),(tie,[-.2,.2])]:
                for u,t in product((.3,.4),ends):
                    for y in (7.18,7.34-.06*t):
                        point = [x+(t if high else u),y+.5*high,z+(u if high else t)]
                        if not np.any(np.all(np.isclose(mesh.vertices,point),axis=1)):
                            return False
    return True


@pytest.mark.parametrize('index',range(16))
@pytest.mark.parametrize('direction',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,direction):
    parts = [m for _,m in core()]
    parts[index].apply_translation(.03*direction)
    assert not seated(parts)


def test_crossed_drifts():
    parts = [m for _,m in core()]
    assert seated(parts)
    assert [m.euler_number for m in parts]==[-6,2,2]*4+[-2]*4
    # Four trunks + sixteen horns + ties + projecting key ends.
    assert sum(m.volume for m in parts)==pytest.approx(4*6.75+16*.3**2+4*7.2*.4*.5+8*.4*.1*.16)
    for i in (1,2):
        key = parts[i]
        axis = 2 if i==1 else 0
        for stroke in np.linspace(0,1.2,61):
            t = key.vertices[:,axis]+2.5-stroke
            gap = 7.34+.5*(i-1)-.06*t-key.vertices[:,1]
            assert gap.min()==pytest.approx(.06*stroke)


def test_village():
    counts = Counter()
    peaks = []
    for role,m in builder('sumba')():
        counts[role]+=1
        if role=='crest':
            peaks.append(m.bounds[1,1])
    assert sorted(peaks)==[18.45]*4+[24.45]*2
    assert counts['fork']==counts['drift']==counts['tusk']==24
    assert counts['rib']==1632 and counts['tread']==60
    assert sum(counts[k] for k in ('straw','reed','honey'))==18432
