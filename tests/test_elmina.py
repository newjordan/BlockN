from collections import Counter
import numpy as np
import pytest
from core.architecture.elmina import chock, cradle, TILT
from core.architecture.timber_monuments import builder


def registered(parts):
    l,f,r,d,p,w = parts
    for m in l,f,r:
        bore = m.vertices[np.isclose(abs(m.vertices[:,2]),.1)]
        if len(bore)!=8 or not np.allclose(np.ptp(bore,axis=0)[1:],[.17,.2]):
            return False
        if not np.allclose(bore.mean(0)[1:],d.centroid[1:]):
            return False
    return (np.allclose(d.centroid,[0,.195,0]) and
            np.allclose(l.vertices[8:],f.vertices[:8]) and
            np.allclose(f.vertices[8:],r.vertices[:8]) and
            np.allclose(p.bounds,[[-.72,.4,-.5],[.72,.48,.5]]) and
            np.allclose(w.vertices[w.vertices[:,1]<.55],p.vertices[p.vertices[:,1]>.44]))


@pytest.mark.parametrize('index',range(6))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,axis):
    parts = [m for _,m in chock()]
    assert registered(parts)
    parts[index].apply_translation(.02*axis)
    assert not registered(parts)


def test_lock():
    parts = [m for _,m in chock()]
    assert all(m.is_volume for m in parts)
    assert all(m.euler_number==0 for m in parts[:3])
    assert sum(m.volume for m in parts[:4])==pytest.approx(1.44*.4+.54*.17*.2)
    for _,m in cradle():
        if m.bounds[1,1]> .6:
            x,y,z = m.vertices[m.vertices[:,1]>.6].T
            assert np.allclose(y,.6+.85*(abs(x)-.6))


def test_launch():
    beam = next(cradle())[1]
    for t in np.linspace(0,10,41):
        moved = beam.copy().apply_translation([0,0,t]).apply_transform(TILT)
        v = moved.vertices@TILT[:3,:3]
        assert np.isclose(v[:,1].min(),-.42)
        assert abs(v[:,2]).max()+6<24
        assert v[:,0].min() < -2.12 and v[:,0].max()>2.12


def test_yard():
    c = Counter(k for k,_ in builder('elmina')())
    assert c['drift']==50 and c['beam']==25 and c['way']==10
    assert c['rib']==420 and c['palm']==12000 and c['keel']==320
