from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.yoshino import crossing, flight
from core.architecture.timber_monuments import builder


def fit(parts):
    # Winding-number occupancy across both sides of every internal cut.
    samples = []
    for sign in (-1,1):
        for dx in (-.58,0,.58):
            y = -.3+sign*dx*.1
            for h,z in product((-1.02,-.98,-.42,-.38,y-.002,y+.002,-.22,-.18),
                               (-.37,-.33,.33,.37)):
                samples.append([7*sign+dx,h,z])
    for x in (-14.98,14.98):
        samples.append([x,-.7,0])
    p = np.array(samples)
    count = np.zeros(len(p))
    for m in parts:
        r = m.triangles[None]-p[:,None,None,:]
        a,b,c = (r/np.linalg.norm(r,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.all(count==1)


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(7))
def test_shift(index,axis):
    parts = [m for _,m in crossing()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert fit(parts)
    parts[index].apply_translation(.06*axis)
    assert not fit(parts)


def test_ascent():
    steps = [m.bounds for r,m in flight() if r=='tread']
    for a,b in zip(steps,steps[1:]):
        np.testing.assert_allclose(a[1,1:],b[0,1:])
    np.testing.assert_allclose(steps[-1][1],[2,4,8])
    counts = Counter(r for r,m in builder('yoshino')())
    assert counts['kusabi']==counts['drift']==24
    assert counts['bearer']==12 and counts['tread']==240
    assert counts['bark']+counts['cedar']==14880
