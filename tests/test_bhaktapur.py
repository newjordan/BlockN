from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.bhaktapur import hook
from core.architecture.timber_monuments import builder


def fit(parts):
    # Winding around both sides of socket walls, lip, keeper and toe seams.
    p = np.array(list(product((-.16,-.12,.12,.16),(-.52,-.48,-.3,-.26,-.02),
                              (-.32,-.28,-.16,-.12,.12,.16,.28,.32))))
    count = np.zeros(len(p))
    for m in parts:
        r = m.triangles[None]-p[:,None,None,:]
        a,b,c = (r/np.linalg.norm(r,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.all(count==1)


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(3))
def test_shift(index,axis):
    parts = [m for _,m in hook()]
    assert fit(parts)
    parts[index].apply_translation(.06*axis)
    assert not fit(parts)


def test_court():
    counts = Counter(r for r,m in builder('bhaktapur')())
    assert counts['tundal']==counts['socket']==counts['keeper']==40
    assert counts['bird']==24 and counts['eye']==408
    assert counts['rosette']==272*13
    assert counts['kawara']==16800
