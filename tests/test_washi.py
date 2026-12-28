from math import pi
import numpy as np
import pytest
from core.architecture import washi
from core.architecture.timber_monuments import builder


def test_journal_lock():
    parts = list(washi.bearing())
    box,base,left,right,key = [m for _,m in parts]
    assert all(m.is_volume and m.euler_number==0 for m in (box,left,right))
    def locked():
        return key is not None and np.isclose(key.bounds[0,1],box.bounds[1,1]) and all(
            key.bounds[0,0]<post.bounds[0,0]<post.bounds[1,0]<key.bounds[1,0] and
            all(np.isclose(post.vertices[:,1:],v[1:]).all(1).any() for v in key.vertices)
            for post in (left,right))
    assert locked()
    key.apply_translation([.21,0,0])
    assert not locked()
    key = None
    assert not locked()


@pytest.mark.parametrize('t',[0,4*pi/3,1.5*pi,5*pi/3])
def test_trip(t):
    p = dict(washi.hammer(t))
    def contact():
        lever = p['helve']
        up = max(lever.face_normals,key=lambda n:n[1])
        gap = p['tappet'].centroid@up-.09-max(lever.vertices@up)
        lift = p['pestle'].bounds[0,1]-p['pulp'].bounds[1,1]
        return min(lift,gap)>-1e-7 and abs(min(lift,gap))<1e-7 and (lift>.1)==(t!=0)
    assert contact()
    p['tappet' if t else 'pulp'].apply_translation([0,.06,0])
    assert not contact()


def test_cascade():
    from collections import Counter
    c = Counter(r for r,m in builder('washi')())
    assert c['pestle']==30 and c['journal']==9 and c['sheet']==1200
