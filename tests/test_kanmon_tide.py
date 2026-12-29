from collections import Counter
from math import pi,cos,sin,sqrt
import numpy as np
import pytest
from core.architecture.kanmon_tide import linkage, hinge, SPAN, yaw
from core.architecture.timber_monuments import builder


def fit(parts):
    for m,z in zip(parts,[-.315,.315,0,0,-.48,.48],strict=True):
        assert np.isclose(m.bounds.mean(0)[2],z)
        r = np.linalg.norm(m.vertices[:,:2],axis=1)
        if m in parts[:3]:
            assert np.isclose(r.min(),.184)
            assert np.count_nonzero(np.isclose(r,.184))==64
        else:
            assert np.allclose(m.bounds.mean(0)[:2],0)


@pytest.mark.parametrize('part',range(6))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in hinge(.15)]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_ring():
    with pytest.raises(ValueError):
        linkage(3.1)
    for rise in np.linspace(-3,3,61):
        d,a = linkage(rise)
        parts = [m for _,m in hinge(a)]
        assert all(m.is_volume for m in parts)
        fit(parts)
        assert .184*cos(pi/32)>.18
        assert parts[0].bounds[1,2]<parts[2].bounds[0,2]
        assert parts[2].bounds[1,2]<parts[1].bounds[0,2]
        for i in range(6):
            s = (-1)**i
            origin = np.array([-d/2,-s*rise/2,-sqrt(3)*d/2])
            end = origin+[26+SPAN*cos(a),s*SPAN*sin(a),0]
            assert np.allclose(yaw(i*pi/3)[:3,:3]@end,
                               yaw((i+1)*pi/3)[:3,:3]@(origin+[0,s*rise,0]))


def test_flotilla():
    c = Counter(role for role,_ in builder('kanmon_tide')())
    assert c['eye']==c['journal']==24 and c['fork']==c['stop']==48
    assert c['tread']==300 and c['strake']==432 and c['gold']==6
    assert c['kawara']>25000
