from collections import Counter
import numpy as np
import pytest
from core.architecture.debre import bond, wall, mantle
from core.architecture.timber_monuments import builder


def seated(parts):
    a,b,rod,key = parts
    for m,z in ((a,-.45),(b,.45)):
        x,y,_ = m.vertices.T
        bore = m.vertices[(abs(x)<.2)&(y>.1)&(y<.5)]
        if len(bore)!=8 or not np.allclose(bore.mean(0),[0,.3,z]):
            return False
    x,y,z = rod.vertices.T
    hole = rod.vertices[(abs(x)<.08)&(z>0)&(z<.9)]
    return (np.allclose(rod.bounds,[[-.27,.03,-.9],[.27,.57,.98]]) and
            np.allclose(key.bounds.mean(0),hole.mean(0)))


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.05)
def test_damage(index,delta):
    parts = [m for _,m in bond()]
    assert seated(parts)
    parts[index].apply_translation(delta)
    assert not seated(parts)


def test_lock():
    a,b,rod,key = [m for _,m in bond()]
    assert all(m.is_volume for m in (a,b,rod,key))
    for m in (a,b):
        assert m.volume==pytest.approx(.3*(3*.6-.32**2))
    assert rod.volume+key.volume*.32/.8==pytest.approx(.54**2*.3+.32**2*1.58)
    for role,m in wall(9):
        if role=='head':
            x,y,z = m.bounds.mean(0)
            assert z==pytest.approx(.04*(-1)**round(x/3+(y-1.3)/3))


def test_hips():
    for a,b,run,base,pitch,rows in [(36,18,5.4,6.83,.45,18),(31,13,12.75,14.48,.8,52)]:
        volume = sum(m.volume for role,m in mantle(a,b,run,base,pitch,rows) if role!='rib')
        assert volume==pytest.approx(.18*4*(a*b-(a-run)*(b-run)))


def test_church():
    c = Counter(r for r,m in builder('debre')())
    assert c['head']==c['cotter']==252 and c['runner']==504
    assert c['mast']==30 and c['indigo']==280 and c['reed']+c['straw']>16000
