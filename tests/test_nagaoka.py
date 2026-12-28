from collections import Counter
import numpy as np
import pytest
from core.architecture.nagaoka import stool
from core.architecture.timber_monuments import builder


def inspect(parts):
    left,right,pin,front,rear,slide = parts
    axis = pin.bounds.mean(0)
    assert np.allclose(axis[[0,2]],0)
    assert np.allclose(slide.bounds.mean(0)[[0,2]],0)
    for side,blade,ring in [(-1,left,front),(1,right,rear)]:
        assert np.allclose(blade.bounds[:,1],[0,slide.bounds[0,1]])
        assert np.allclose(blade.bounds[:,2],side*.112+np.array([-.11,.11]))
        assert np.allclose(ring.bounds[:,2],side*.264+np.array([-.04,.04]))
        for m,r in [(blade,.081),(ring,.08)]:
            radii = np.linalg.norm((m.vertices-axis)[:,:2],axis=1)
            assert np.isclose(radii,r).sum()==48


@pytest.mark.parametrize('part',range(6))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.05)
def test_damage(part,delta):
    parts = [m for _,m in stool(.72)]
    inspect(parts)
    parts[part].apply_translation(delta)
    with pytest.raises(AssertionError):
        inspect(parts)


def test_slide():
    last = 0
    area = 12*np.sin(np.pi/12)
    for angle in np.linspace(.18,1.2,61):
        parts = [m for _,m in stool(angle)]
        inspect(parts)
        assert all(m.is_volume for m in parts)
        assert parts[0].volume==pytest.approx((3.5*.34-area*.081**2)*.22)
        assert parts[2].volume==pytest.approx(area*.08**2*.7)
        assert parts[-1].bounds[0,1]>last
        last = parts[-1].bounds[0,1]
    with pytest.raises(ValueError):
        list(stool(1.21))


def test_fans():
    c = Counter(r for r,_ in builder('nagaoka')())
    assert c['blade']==c['collar']==800 and c['pin']==400
    assert c['hashira']==c['ishi']==450 and c['kusabi']==900
    assert c['indigo']==c['kawara']==14400 and c['bench']==100
