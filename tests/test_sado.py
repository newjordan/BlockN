from collections import Counter
import numpy as np
import pytest
from core.architecture.sado import drive
from core.architecture.timber_monuments import builder


def registered(parts):
    for i in (3,6):
        eye,pin,head = parts[i:i+3]
        for m in (eye,pin,head):
            if not np.allclose(m.bounds.mean(0)[:2],eye.bounds.mean(0)[:2],atol=1e-7):
                return False
        if not np.allclose([eye.bounds[1,2],pin.bounds[1,2],head.bounds[1,2]],[-3,-3,-3.56]):
            return False
    return True


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(3,9))
def test_displaced(index,axis):
    parts = [m for _,m in drive(.6)]
    assert registered(parts)
    parts[index].apply_translation(.02*axis)
    assert not registered(parts)


def test_stroke():
    heights = []
    for a in np.linspace(0,2*np.pi,65):
        parts = [m for _,m in drive(a)]
        assert registered(parts)
        top,base = [parts[i].bounds.mean(0) for i in (3,6)]
        assert np.isclose(np.linalg.norm(top-base),12)
        assert np.isclose(base[0],0)
        assert np.allclose(parts[2].centroid,(top+base)/2)
        assert np.isclose(parts[-1].bounds[0,1],base[1]-8)
        heights.append(base[1])
        for i in (3,6):
            eye,pin = parts[i:i+2]
            center = pin.bounds.mean(0)[:2]
            radii = np.linalg.norm(eye.vertices[:,:2]-center,axis=1)
            assert radii.min()*np.cos(np.pi/48)>np.linalg.norm(pin.vertices[:,:2]-center,axis=1).max()
    assert np.allclose([min(heights),max(heights)],[-14,-10])


def test_hall():
    c = Counter(r for r,_ in builder('sado')())
    assert c['race']==176 and c['board']==2816
    assert c['tread']==192 and c['rim']==384 and c['eye']==4
    assert c['kawara']==14144
