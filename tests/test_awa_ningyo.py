from collections import Counter
from math import tau
import numpy as np
import pytest
from core.architecture.awa_ningyo import race, stage, STEP
from core.architecture.timber_monuments import builder


def fits(parts):
    left,right,key = parts
    # Eight key corners touch the two stepped sockets (bottom recessed below lap).
    corners = key.vertices.copy()
    corners[:,1] = np.maximum(corners[:,1],1)
    for m,y in ((right,1),(left,1.6)):
        for p in corners[np.isclose(corners[:,1],y)]:
            if not np.any(np.linalg.norm(m.vertices-p,axis=1)<1e-6):
                return False
    return np.allclose(key.bounds[:,1],[.88,1.6])


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.025)
def test_damage(index,delta):
    p = [list(race(i))[0][1] for i in (23,0)]+[list(race(0))[1][1]]
    assert fits(p)
    p[index].apply_translation(delta)
    assert not fits(p)


def test_circle():
    for i in range(24):
        (_,m),(_,key) = race(i)
        assert fits([next(race((i-1)%24))[1],m,key])
        area = (6.5**2-5.5**2)/2*(3*np.sin(STEP)+2*np.sin(.34*STEP)+np.sin(.32*STEP))
        assert np.isclose(m.volume+key.volume*.6/.72,area*.6)
    for angle in np.linspace(0,tau,49):
        shoes = []
        for role,m in stage(angle):
            if role=='hub':
                break
            if role=='shoe':
                shoes.append(m)
                assert np.allclose(m.bounds[:,1],[1.6,1.88])
                radii = np.linalg.norm(m.vertices[:,[0,2]],axis=1)
                assert radii.min()*np.cos(STEP/2)>5.5 and radii.max()<6.5*np.cos(STEP/2)
        assert len(shoes)==24


def test_palace():
    c = Counter(r for r,m in builder('awa_ningyo')())
    assert c['post']==168 and c['key']==c['shoe']==72 and c['robe']==27
    assert c['mat']==3360 and c['spire']==3 and c['kawara']>12000
