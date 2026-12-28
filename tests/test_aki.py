from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.aki import packet
from core.architecture.timber_monuments import builder


def fit(parts):
    # Flatten the chord relative to the bottom ply; compare across both cheeks.
    base = parts[0].vertices
    x0 = base[:,0].min()
    ends = [base[np.isclose(base[:,0],x),1].min() for x in (x0,x0+2)]
    def has(m,x,h,z):
        p = [x+x0, ends[0]+x*(ends[1]-ends[0])/2+h,z]
        return np.linalg.norm(m.vertices-p,axis=1).min()<1e-7
    for i,a in enumerate((.45,1.25)):
        for side,x,k in product((-1,1),(a,a+.3),(0,1)):
            h = .2+.3*i+.2*k
            if not has(parts[i+k],x,h,.32*side) or not has(parts[3+i],x,h,.46*side):
                return False
    return True


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
def test_damage(index,axis):
    parts = [m for _,m in packet(-14)]
    assert fit(parts)
    parts[index].apply_translation(.04*axis)
    assert not fit(parts)


def test_bows():
    for upper in (True,False):
        end = None
        for a in range(-16,16,2):
            parts = [m for _,m in packet(a,upper)]
            assert fit(parts)
            # Key projections beyond the two cheeks excluded from net volume.
            assert sum(m.volume for m in parts[:3]) == pytest.approx((2*.9-2*.3*.2)*.64)
            v = np.vstack([m.vertices for m in parts[:3]])
            if end is not None:
                np.testing.assert_allclose(end,sorted(v[v[:,0]==a,1]))
            end = sorted(v[v[:,0]==a+2,1])


def test_palace():
    counts = Counter(r for r,m in builder('aki')())
    assert counts['string']==25 and counts['butt']==9
    assert counts['oak']==1600 and counts['heart']==1600 and counts['sap']==800
    assert counts['kawara']==4800 and counts['web']==375
