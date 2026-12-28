from collections import Counter
import numpy as np
import pytest
from core.architecture.irrawaddy import scarf
from core.architecture.timber_monuments import builder


def seated(parts):
    root,boom,*pins = parts
    if not np.allclose(root.bounds[0],[-6.5,-.32,-.3]) or not np.allclose(boom.bounds[1],[2.9,.32,.3]):
        return False
    for s,pin in zip((-1,1),pins):
        if not np.allclose(pin.bounds[:,1],[-.5,.5]):
            return False
        for x,y,z in pin.vertices:
            for h,beam in [(-.32,root),(0,root),(0,boom),(.32,boom)]:
                corner = [x+s*.28*(h-y),h,z]
                if np.linalg.norm(beam.vertices-corner,axis=1).min()>1e-8:
                    return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(4))
def test_damage(index,axis):
    parts = [m for _,m in scarf()]
    assert seated(parts)
    parts[index].apply_translation(.03*axis)
    assert not seated(parts)


def test_lap():
    root,boom,*pins = [m for _,m in scarf()]
    assert root.is_volume and boom.is_volume
    assert root.volume+boom.volume==pytest.approx((9.4*.6-2*.2**2)*.64)
    for s,pin in zip((-1,1),pins):
        assert pin.is_volume and pin.volume==pytest.approx(.04)
        for dy in np.linspace(0,.82,42):
            x,y,z = (pin.vertices+[s*.28*dy,dy,0]).T
            assert np.allclose(abs(x-s*(.5+.28*y)),.1)


def test_fleet():
    counts = Counter(role for role,_ in builder('irrawaddy')())
    assert counts['spire']==3 and counts['bottom']==456
    assert counts['boom']==counts['inboard']==66 and counts['drift']==132
    assert counts['strake']==8208 and counts['pillar']==30
    assert counts['kawara']>9000
