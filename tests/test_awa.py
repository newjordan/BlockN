from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.awa import bearing
from core.architecture.timber_monuments import builder


def fit(parts):
    p = np.array(list(product((-.44,-.39,-.18,-.14,.14,.18,.39),(-.02,.02,.24,.28,.36,.4),
                              (-.76,-.72,-.54,-.50,.50,.54,.72,.76))))
    # Outer head samples lie inside the head only at the key stations.
    p = p[(p[:,0]>-.42) | ((abs(p[:,2])>.52) & (abs(p[:,2])<.74) & (p[:,1]>.21))]
    count = np.zeros(len(p))
    for m in parts:
        r = m.triangles[None]-p[:,None,None,:]
        a,b,c = (r/np.linalg.norm(r,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.all(count==1)


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(4))
def test_shift(index,axis):
    parts = [m for _,m in bearing()]
    assert all(m.body_count==1 for m in parts)
    assert fit(parts)
    parts[index].apply_translation(.06*axis)
    assert not fit(parts)


def test_hall():
    counts = Counter(r for r,m in builder('awa')())
    assert counts['pan']==counts['lid']==12 and counts['cotter']==24
    assert counts['spoke']==288 and counts['journal']==6
    assert counts['web']==192 and counts['spire']==3
    assert counts['kawara']>10000 and counts['column']==76
