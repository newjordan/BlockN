from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.agematsu import guides, leaf
from core.architecture.timber_monuments import builder


def seated(parts):
    p = np.array([(x,y,s*z) for x,z,s in product((-.33,-.31,.31,.33),
                    (3.54,3.56,3.71,3.73,3.95,3.97,4.09,4.11),(-1,1))
                  for y in (7.99,8.01,8.79,8.81,9.14+.16*x,9.16+.16*x)
                  if y<8.8 or (3.72<z<3.96 and y<9.15+.16*x) or abs(x)<.32 and 3.55<z<4.1])
    count = np.zeros(len(p))
    for m in parts:
        d = m.triangles[None]-p[:,None,None,:]
        a,b,c = (d/np.linalg.norm(d,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.all(count==1)
@pytest.fixture(scope='module')
def joint():
    parts = [m for _,m in guides()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert seated(parts)
    return parts


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(5))
def test_shift(joint,index,axis):
    parts = joint.copy()
    parts[index] = parts[index].copy().apply_translation(.12*axis)
    assert not seated(parts)


def test_travel():
    jamb = next(guides())[1]
    slot = jamb.vertices[abs(jamb.vertices[:,2])==3.4]
    assert np.isclose(abs(slot[:,0]).min(),.23)
    for lift in np.linspace(0,4,41):
        for role,m in leaf(lift):
            assert m.bounds[0,1]>=0 and m.bounds[1,1]<=8
            if role=='gate':
                assert abs(m.vertices[:,0]).max()<.23
                assert 3<abs(m.vertices[:,2]).max()<3.4
            else:
                assert abs(m.vertices[:,2]).max()<3


def test_cascade():
    counts = Counter()
    edges = Counter()
    for r,m in builder('agematsu')():
        counts[r] += 1
        if r=='board':
            x,y,z = m.vertices.T
            for end in (x.min(),x.max()):
                edges[end,round(y[x==end].max(),5),z.min()] += 1
    assert all(n==(1 if x in (-38,58) else 2) for (x,y,z),n in edges.items())
    assert counts['jamb']==counts['kusabi']==8
    assert counts['gate']==40 and counts['board']==2304
    assert counts['crib']==176 and counts['binder']==1320
    assert counts['kawara']==counts['roll']==6912
