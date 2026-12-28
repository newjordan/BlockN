from collections import Counter
import numpy as np
import pytest
from core.architecture.saimaa_opera import heel, skin, frame
from core.architecture.timber_monuments import builder


def fits(parts):
    socket,blade,low,high = parts
    for m,depths in [(socket,[-.48,-.18,.18,.48]),(blade,[-.18,.18])]:
        x,y,z = m.vertices.T
        bore = np.isclose(abs(x),.13) & (y>.3) & (y<.7)
        points = set(map(tuple,np.round(m.vertices[bore],6)))
        if points!={(u,v,w) for u in (-.13,.13) for v in (.4,.64) for w in depths}:
            return False
    for key,flat in [(low,.4),(high,.64)]:
        x,y,z = key.vertices.T
        if not np.allclose(abs(x),.13) or not np.allclose(abs(z),.72):
            return False
        if not np.all(np.isclose(y,flat)|np.isclose(y,.52+.1*z)):
            return False
    return True


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.02)
def test_damage(index,delta):
    parts = [m for _,m in heel()]
    assert fits(parts)
    parts[index].apply_translation(delta)
    assert not fits(parts)


def test_stock_and_bearing():
    assert sum(m.volume for _,m in heel())==pytest.approx(1.2**2*.96+.48*.26*.24)
    for z in range(16,57,2):
        mast,socket,blade,_,_,*rest = [m for _,m in frame(z)]
        assert mast.bounds[1,1]==socket.bounds[0,1]
        assert blade.bounds[1,1]==pytest.approx(rest[6].bounds[0,1])
        assert np.allclose(blade.centroid[[0,2]],mast.centroid[[0,2]])


def test_skin():
    def edge(i,j,z):
        v = skin(i,j).vertices
        return set(map(tuple,v[v[:,2]==z].round(7)))
    for j in range(79):
        z = 16.5+j*.5
        assert len(edge(14,j,z)&edge(14,j+1,z))==4


def test_opera():
    c = Counter(role for role,m in builder('saimaa_opera')())
    assert (c['mast'],c['socket'],c['reverse'],c['web'],c['seat'],c['tier'])==(210,210,210,2100,8400,200)
