from collections import Counter
import numpy as np
import pytest
from core.architecture.timber_monuments import builder
from core.architecture.wakamatsu import clamp


def fitted(parts):
    jaw,axle,key = parts
    if not np.allclose(axle.bounds[:,0],[-.6,.52]) or not np.allclose(key.bounds[:,2],[-.78,.78]):
        return False
    for x in (-.12,.12):
        for z in (-.55,-.2,.2,.55):
            for y in (.11,.44+.15*z):
                if np.linalg.norm(jaw.vertices-[x,y,z],axis=1).min()>1e-8:
                    return False
    return (np.allclose(axle.bounds[:,1:],[[-.11,-.2],[.11,.2]]) and
            np.allclose(key.bounds[:,0],[-.12,.12]) and np.isclose(key.bounds[0,1],.11))


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(3))
def test_damage(index,axis):
    parts = [m for _,m in clamp()]
    assert fitted(parts)
    parts[index].apply_translation(.025*axis)
    assert not fitted(parts)


def test_keeper():
    jaw,axle,key = [m for _,m in clamp()]
    assert all(m.is_volume for m in (jaw,axle,key))
    assert jaw.volume==pytest.approx(.64*(1.1*2.64-.4*.83)-.24*.7*.33)
    assert key.volume==pytest.approx(.24*1.56*.33)
    for dz in np.linspace(0,1.33,68):
        x,y,z = key.vertices.T
        assert np.all(y<=.44+.15*(z+dz)+1e-8)
    assert np.any(y>.44+.15*(z-.01))


def test_choirs():
    c = Counter()
    steps = []
    for role,m in builder('wakamatsu')():
        c[role] += 1
        if role=='tread':
            steps.append(m.bounds[1,1])
    assert steps==pytest.approx(np.arange(1,161)*.15)
    assert c['jaw']==c['keeper']==c['axle']==c['hide']==80
    assert c['lacquer']==1280 and c['kawara']==17408
