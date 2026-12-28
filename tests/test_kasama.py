from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kasama import heel, bent
from core.architecture.timber_monuments import builder


def registered(parts):
    p = np.array(list(product((.01,.67,.69,1.11,1.13,3.35,3.37),
                              (.01,.31,.33,.52,.54,.99),(-.51,-.25,-.23,.23,.25,.51))))
    p = np.vstack([p,[.9,.6,-.84],[.9,.6,.84],
                   *[[.9,.79-.12*z+d,z] for z in (-.4,.2,.4) for d in (-.004,.004)]])
    count = np.zeros(len(p))
    for m in parts:
        r = m.triangles[None]-p[:,None,None,:]
        a,b,c = (r/np.linalg.norm(r,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.all(count==1)


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(3))
def test_shift(index,axis):
    parts = [m for _,m in heel()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert registered(parts)
    parts[index].apply_translation(.05*axis)
    assert not registered(parts)


def test_bearing():
    for z in range(0,81,4):
        frame = list(bent(z))
        for role,m in frame:
            if role!='pillar':
                continue
            top = m.vertices[m.vertices[:,1]>z/4+5]
            assert np.allclose(top[:,1],10+top[:,2]/4)
            assert any(np.all((top>=t.bounds[0])&(top<=t.bounds[1])) for r,t in frame if r=='tie')
    counts = Counter(r for r,m in builder('kasama')())
    assert counts['spar']==counts['wedge']==counts['pillar']==42
    assert counts['tread']==200 and counts['saggar']==270
    assert counts['kawara']==12600
