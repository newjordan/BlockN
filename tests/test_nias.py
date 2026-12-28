from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.nias import foot, bent
from core.architecture.timber_monuments import builder


def registered(parts):
    # Sample both sides of the sheared tenon and key cuts, including key ends.
    p = np.array(list(product((-.39,-.37,-.14,-.12,.12,.14,.37,.39),
                              (.01,.38,.40,.60,.62,.99),(-.65,-.26,-.24,.24,.26,.65))))
    p[:,0] += p[:,1]-1
    p = np.vstack([p,[-.5,.5,.93],[-.5,.5,-.93]])
    count = np.zeros(len(p))
    for m in parts:
        r = m.triangles[None]-p[:,None,None,:]
        a,b,c = (r/np.linalg.norm(r,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.all(count==1)


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(3))
def test_shift(index,axis):
    parts = [m for _,m in foot()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert registered(parts)
    parts[index].apply_translation(.05*axis)
    assert not registered(parts)


def test_bearing():
    frame = list(bent())
    for role,m in frame:
        if role not in ('raker','pile'):
            continue
        top = m.vertices[m.vertices[:,1]==7]
        assert len(top)>0
        assert any(np.all((top>=cap.bounds[0])&(top<=cap.bounds[1])) for r,cap in frame if r=='cap')
    counts = Counter(r for r,m in builder('nias')())
    assert counts['raker']==counts['sleeper']==counts['key']==52
    assert counts['pile']==91 and counts['tread']==41
    assert counts['palm']+counts['fibre']==14112
