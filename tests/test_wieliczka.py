from collections import Counter
import numpy as np
import pytest
from core.architecture.wieliczka import spiders
from core.architecture.timber_monuments import builder


def seated(parts):
    shaft,*rest = parts
    if not np.allclose(shaft.bounds,[[-.36,-.36,-3],[.36,.36,3]]):
        return False
    for s,boss,key in zip((-1,1),rest[::2],rest[1::2]):
        if not np.allclose(key.bounds.mean(0)[[0,2]],[0,1.5*s]):
            return False
        for m in (boss,key):
            x,y,z = m.vertices.T
            roof = (y>.36)&(y<.8)&np.isclose(abs(x),.13)
            if roof.sum()!=4 or not np.allclose(y[roof],.55+.18*(s*z[roof]-1.5)):
                return False
        if not np.allclose(boss.bounds.mean(0),[0,0,s*1.5]):
            return False
    return True


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,axis):
    parts = [m for _,m in spiders()]
    assert seated(parts)
    parts[index].apply_translation(axis*.03)
    assert not seated(parts)


def test_keyways():
    shaft,*rest = [m for _,m in spiders()]
    assert shaft.volume==pytest.approx((.72**2-.12*.26)*6)
    for s,boss,key in zip((-1,1),rest[::2],rest[1::2]):
        assert boss.volume==pytest.approx((1.6**2-.72**2-.19*.26)*.68)
        assert key.volume==pytest.approx(.31*.26*1.08)
        for travel in np.linspace(0,.88,45):
            x,y,z = key.vertices.T
            top = y>.36
            profile = np.polyfit(s*z[top]+travel,y[top],1)
            for station in (-.34,.34):
                assert np.polyval(profile,1.5+station)<=.55+.18*station+1e-10


def test_shafts():
    c = Counter(role for role,_ in builder('wieliczka')())
    assert c['boss']==c['drift']==6 and c['spoke']==24
    assert c['crib']==c['cross']==1320 and c['board']==2440
    assert c['shingle']==16128 and c['rim']==192
