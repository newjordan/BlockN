from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kumano import bent, HEIGHT, RISE, RADII
from core.architecture.timber_monuments import builder


def seated(parts):
    probes = []
    for r in RADII:
        for dx,z in product((-.175,-.145,-.09,-.07,.07,.09,.145,.175),
                            (-.31,-.18,-.16,.16,.18,.31)):
            for y in (-1.21,-1.19,-.99,-.97,-.83+.12*z,-.81+.12*z,-.66,-.64):
                probes.append([r+dx,y,z])
    p = np.array(probes)
    count = np.zeros(len(p))
    for m in parts:
        d = m.triangles[None]-p[:,None,None,:]
        a,b,c = (d/np.linalg.norm(d,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.all(count==1)


@pytest.fixture(scope='module')
def joint():
    parts = [m for _,m in bent(HEIGHT)]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert seated(parts)
    return parts


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(5))
def test_shift(joint,index,axis):
    parts = joint.copy()
    parts[index] = parts[index].copy().apply_translation(.12*axis)
    assert not seated(parts)


def test_pilgrim_route():
    counts = Counter()
    prev = None
    for r,m in builder('kumano')():
        counts[r] += 1
        if r=='stringer':
            if counts[r]%3==1:
                beams = []
            beams.append(m.vertices[[2,3,6,7],1])
        if r=='tread':
            np.testing.assert_allclose(beams,[m.vertices[[0,1,4,5],1]]*3)
            top = m.vertices[[2,3,6,7]]
            np.testing.assert_allclose(top[:,1],counts[r]*RISE)
            if prev is not None:
                np.testing.assert_allclose(top[::2],prev+[0,RISE,0],atol=1e-10)
            prev = top[1::2]
    np.testing.assert_allclose(prev,[[17.9,HEIGHT,0],[23.1,HEIGHT,0]],atol=1e-10)
    assert counts['radial']==36 and counts['kusabi']==72
    assert counts['tread']==280 and counts['stringer']==840
    assert counts['bark']+counts['cedar']==32744
