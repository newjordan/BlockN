from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.barsana import course
from core.architecture.timber_monuments import builder


def fit(parts):
    # Winding-number occupancy across both sides of every internal cut.
    samples = []
    for center,z,y in product((-4,4),(8.01,8.25,8.49),(.01,.39)):
        width = .14+.22*(z-8)
        for sign in (-1,1):
            for d in (-.001,.001):
                samples.append([center+sign*(width+d),y,z])
        samples.extend([[center,y,8.51],[center,y,8.65],[center,y,.01]])
    p = np.array(samples)
    count = np.zeros(len(p))
    for m in parts:
        r = m.triangles[None]-p[:,None,None,:]
        a,b,c = (r/np.linalg.norm(r,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.all(count==1)


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(3))
def test_shift(index,axis):
    parts = [m for _,m in course()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert fit(parts)
    parts[index].apply_translation(.06*axis)
    assert not fit(parts)


def test_close():
    counts = Counter(r for r,m in builder('barsana')())
    assert counts['socket']==45 and counts['tail']==90
    assert counts['mast']==15 and counts['gold']==45
    assert counts['slate']+counts['ash']+counts['bark']==3*(5120+1920+1800+2048)+2592


def test_stack():
    logs = [m.bounds for r,m in builder('barsana')() if r=='socket']
    for i in range(0,45,15):
        for a,b in zip(logs[i:i+14],logs[i+1:i+15]):
            assert a[1,1]==pytest.approx(b[0,1])
