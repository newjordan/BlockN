from collections import Counter
import numpy as np
import pytest
from core.architecture.nachi import outrigger, balcony
from core.architecture.timber_monuments import builder


def fit(parts):
    post,arm,key = parts
    # Compare actual shoulder and eye vertices to the adjoining surfaces.
    mouth = post.vertices[np.isclose(abs(post.vertices[:,0]),.18) &
                          (post.vertices[:,1]>-1) & (post.vertices[:,1]<0)]
    if len(mouth)!=8 or np.linalg.norm(mouth[:,None]-arm.vertices,axis=2).min(1).max()>1e-8:
        return False
    eye = arm.vertices[(arm.vertices[:,2]>.3)&(arm.vertices[:,2]<.7)&
                       (arm.vertices[:,1]>-.8)&(arm.vertices[:,1]<-.3)]
    planes = key.facets_normal
    origins = key.facets_origin
    dist = (eye[:,None]-origins)*planes
    return len(eye)==8 and np.all((abs(dist.sum(2))<1e-8).sum(1)==2)


@pytest.mark.parametrize('i',range(3))
@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
def test_damage(i,axis):
    parts = [m for _,m in outrigger()]
    assert fit(parts)
    parts[i].apply_translation(.03*axis)
    assert not fit(parts)


def test_drive():
    post,arm,key = [m for _,m in outrigger()]
    assert all(m.is_volume for m in (post,arm,key))
    assert post.volume==pytest.approx(.8*.8*6.2-.36*.8*.7)
    assert arm.volume==pytest.approx(.64*.7*3.6+.36*.7*1.34-.36*.22*.24)
    for shift in np.linspace(-.82,0,83):
        x = np.linspace(-.18,.18,37)
        local = x-shift
        active = local<=.63
        assert np.all(-.44-.13*local[active]<=-.44-.13*x[active]+1e-12)
        assert key.bounds[0,2]==pytest.approx(post.bounds[1,2])


@pytest.mark.parametrize('w',[4,5,6])
def test_bearing(w):
    parts = list(balcony(w))
    for r,m in parts:
        if r=='board':
            for role,arm in parts:
                if role=='arm':
                    assert m.bounds[0,1]==pytest.approx(arm.bounds[1,1])
                    assert arm.bounds[0,2]<=m.bounds[0,2]<m.bounds[1,2]<=arm.bounds[1,2]


def test_complex():
    c = Counter(r for r,_ in builder('nachi')())
    assert c['pier']==c['arm']==c['drift']==15
    assert c['tread']==54 and c['hijiki']==144
    assert c['kawara']==96*(50+45+40)
