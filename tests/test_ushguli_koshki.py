from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.ushguli_koshki import balcony, STATIONS
from core.architecture.timber_monuments import builder


def check(parts):
    for i,x in enumerate(STATIONS):
        for j,z in enumerate((-4,-2)):
            for m,ys in [(parts[j],(0,.7)),(parts[2+3*i],(.7,1.3)),(parts[3+3*i+j],(-.17,1.3))]:
                for a,h,b in product((-.08,.08),ys,(-.08,.08)):
                    assert np.linalg.norm(m.vertices-[x+a,h,z+b],axis=1).min()<1e-9


@pytest.mark.parametrize('i,d',list(product(range(17),range(3))))
def test_shift(i,d):
    parts = [m for _,m in balcony(7)]
    parts[i].apply_translation(np.eye(3)[d]*.03)
    with pytest.raises(AssertionError):
        check(parts)


def test_housing():
    for depth in (5.5,6.25,7,7.75):
        parts = [m for _,m in balcony(depth)]
        check(parts)
        assert all(m.is_volume and m.body_count==1 for m in parts)
        assert sum(m.volume for m in parts)==pytest.approx(
            20*.64*.7+5*.6*((depth+.4)*.84-2*.64*.24)+10*.16**2*.17)


def test_settlement():
    counts = Counter(role for role,m in builder('ushguli_koshki')())
    assert counts['hood']==9
    assert counts['arm']==265 and counts['pin']==530
    assert counts['slate']+counts['ash']+counts['kawara']==10944
