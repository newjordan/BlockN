from collections import Counter
from math import pi, sin, cos
import numpy as np
import pytest
from core.architecture.kanda import shoulder
from core.architecture.timber_monuments import builder


def seated(parts):
    *eyes,pin,cap = parts
    for eye,z in zip(eyes,(-.44,.44,0)):
        bore = eye.vertices[np.linalg.norm(eye.vertices[:,:2],axis=1)<.24]
        if len(bore)!=64 or not np.allclose(bore.mean(0),[0,0,z]):
            return False
        if not np.allclose(np.linalg.norm(bore[:,:2],axis=1),.164):
            return False
    return np.allclose(pin.bounds.mean(0),0) and np.allclose(cap.bounds.mean(0),[0,0,.79])


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(5))
def test_damage(index,axis):
    parts = [m for _,m in shoulder(.29)]
    assert seated(parts)
    parts[index].apply_translation(.03*axis)
    assert not seated(parts)


def test_sweep():
    area = 16*.164**2*sin(pi/16)
    for angle in np.linspace(-.23,.81,53):
        parts = [m for _,m in shoulder(angle)]
        assert seated(parts) and all(m.is_volume for m in parts)
        rear,front,arm,pin,_ = parts
        assert rear.volume==pytest.approx((1.43*1.02-area)*.28)
        assert arm.volume==pytest.approx((3.39*.68-area)*.56)
        assert rear.bounds[1,2]<arm.bounds[0,2]<arm.bounds[1,2]<front.bounds[0,2]
        # Even at half-facet misalignment the circumcircle fits the incircle.
        assert np.linalg.norm(pin.vertices[:,:2],axis=1).max()<.164*cos(pi/32)


def test_parade():
    counts = Counter(role for role,_ in builder('kanda')())
    assert counts['mask']==3 and counts['pillar']==24 and counts['axle']==6
    assert counts['rocker']==counts['pivot']==6 and counts['cheek']==12
    assert counts['hanger']==576 and counts['rib']==240 and counts['board']==360
