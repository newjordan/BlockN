from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kerimaki import heel, cupola
from core.architecture.timber_monuments import builder


def fit(parts):
    # Winding-number occupancy across both sides of every internal cut.
    p = np.array(list(product((-.32,-.28,-.12,-.08,.08,.12,.28,.32),
                              (24.38,24.42,24.66,24.7,24.88,24.92,25.18,25.22),
                              (-10.14,-10.10,-9.9,-9.86))))
    p = np.vstack((p,[[-.48,24.65,-10],[-.52,24.65,-10],[.78,24.75,-10]]))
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
    assert fit(parts)
    parts[index].apply_translation(.06*axis)
    assert not fit(parts)


def test_rib_bearings():
    pieces = [(r,m) for r,m in cupola() if r in ('fork','rib','ring')]
    fork,*ribs,crown = [m for _,m in pieces[1:]]
    assert len(ribs)==18
    for a,b in zip([fork]+ribs,ribs+[crown]):
        common = set(map(tuple,a.vertices.round(6))) & set(map(tuple,b.vertices.round(6)))
        if b is crown:
            assert a.bounds[1,2]==pytest.approx(b.bounds[0,2])
            assert b.bounds[0,1]<=a.bounds[0,1]<a.bounds[1,1]<=b.bounds[1,1]
        else:
            assert len(common)==4


def test_church():
    counts = Counter(r for r,m in builder('kerimaki')())
    assert counts['fork']==counts['bolt']==counts['shoe']==8
    assert counts['rib']==144 and counts['gallery']==288
    assert counts['tread']==400 and counts['stringer']==32
    assert counts['slate']+counts['blue']==8064
