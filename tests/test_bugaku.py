from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.bugaku import cradle, raft
from core.architecture.timber_monuments import builder


def fit(parts):
    p = np.array(list(product((-.03,.03),(.63,.97,1.03,1.17,1.23),(-.27,-.23,.23,.27))))
    probes = []
    for s in (-1,1):
        probes.extend([(s*.96,1.24,-.65),(s*.96,.98,-.48),(s*.96,1.1,.59)])
        for edge in (.8,.88,1.04,1.12):
            q = p+[edge*s,0,0]
            x,y,z = abs(q[:,0]),q[:,1],abs(q[:,2])
            probes.extend(q[(y<1)|((x>.8)&(x<1.12)&((z<.25)|((x>.88)&(x<1.04)&(y<1.2))))])
    count = np.zeros(len(probes))
    for m in parts:
        r = m.triangles[None]-np.array(probes)[:,None,None,:]
        a,b,c = (r/np.linalg.norm(r,axis=-1,keepdims=True)).transpose(2,0,1,3)
        count += abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
    return np.all(count==1)


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(4))
def test_shift(index,axis):
    parts = [m for _,m in cradle()]
    assert all(m.body_count==1 for m in parts)
    assert fit(parts)
    parts[index].apply_translation(.06*axis)
    assert not fit(parts)


def test_raft():
    stock = list(raft())
    for i,(role,m) in enumerate(stock):
        if role=='float':
            for j in range(9):
                sling,cap = (stock[i+1+4*j+k][1] for k in (0,1))
                assert cap.bounds[0,1]==pytest.approx(m.bounds[1,1])
                assert np.allclose(sling.bounds[:,0],m.bounds[:,0]+[-.32,.32])
                assert m.bounds[0,1]==pytest.approx(sling.bounds[0,1]+.4)


def test_theatre():
    c = Counter(r for r,m in builder('bugaku')())
    assert c['sling']==c['cap']==81 and c['kusabi']==162
    assert c['pile']==112 and c['seat']==270 and c['pillar']==84
    assert c['kawara']>13000 and c['taiko']==2


def test_export_recentering():
    piles = []
    for role,m in builder('bugaku')():
        if role=='pile':
            piles.append(m.bounds.mean(0))
            m.apply_translation(-m.vertices[0])
            if len(piles)==2:
                break
    assert np.allclose(piles[0],piles[1]*np.array([-1,1,1]))
