from collections import Counter
from math import sin, pi
import numpy as np
import pytest
from trimesh.proximity import closest_point_naive
from core.architecture.suo_noh import cradle, wing
from core.architecture.timber_monuments import builder


def fit(parts):
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert np.allclose(parts[-1].bounds,[[-.51,-2.6,-.51],[.51,-1.13,.51]])
    for i,s in enumerate((-1,1)):
        throat,key,foot = parts[3*i:3*i+3]
        assert np.allclose(foot.bounds,[[s*.84-.13,-5,-.5],[s*.84+.13,-1.64,.5]])
        for hand in (-1,1):
            pts = [[hand*.62+d*w,y,z*s] for d in (-1,1) for y in (-1.64,-1.4)
                   for z,w in ((0,.07),(.32,.15))]
            for m in (throat,parts[1 if hand<0 else 4]):
                assert closest_point_naive(m,pts)[1].max()<1e-8
    assert sum(parts[i].volume for i in (0,1,3,4))==pytest.approx(.24*(2.2-20*.415**2*sin(pi/20)))
    assert .4 < .415*np.cos(pi/40) < .51


def test_fit():
    fit([m for _,m in cradle()])


@pytest.mark.parametrize('i',range(7))
@pytest.mark.parametrize('axis',range(3))
def test_damage(i,axis):
    parts = [m for _,m in cradle()]
    parts[i].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_tide():
    for lift in np.linspace(0,.6,13):
        for role,m in wing(lift):
            if role=='apron':
                assert np.allclose(m.bounds[:,1],[-.12,lift])
                for z in (4,8,24,28):
                    face = m.vertices[m.vertices[:,2]==z]
                    if len(face):
                        assert face[:,1].max()==pytest.approx(lift if z in (8,24) else 0)
            elif role=='eye':
                assert m.bounds[1,1]==pytest.approx(lift)
            elif role=='stop':
                assert m.bounds[0,1]>=lift
    with pytest.raises(ValueError):
        list(wing(.61))


def test_court():
    counts = Counter(r for r,_ in builder('suo_noh')())
    assert counts['jar']==25 and counts['chigiri']==50
    assert counts['guide']==16 and counts['float']==4 and counts['spire']==2
    assert counts['kawara']>20000
