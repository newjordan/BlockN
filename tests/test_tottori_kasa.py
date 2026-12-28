from collections import Counter
import numpy as np
import pytest
from core.architecture.tottori_kasa import fork, canopy, PITCH
from core.architecture.timber_monuments import builder


def fits(parts):
    for m,r,count in zip(parts,[.09,.09,.104],[32,16,16]):
        x,y,z = m.vertices.T
        ring = np.isclose(np.hypot(x-1.6,y),r)
        if ring.sum()!=count or not np.isclose(z[ring].mean(),0):
            return False
    return True


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.02)
def test_damage(index,delta):
    parts = [m for _,m in fork(.24)]
    assert fits(parts)
    parts[index].apply_translation(delta)
    assert not fits(parts)


def test_motion():
    assert .104*np.cos(np.pi/8)>.09
    for angle in np.linspace(.18,1.1,93):
        stream = canopy(34,angle,0)
        mast,cap,cheek,pin,stay,boss,rib = [next(stream)[1] for _ in range(7)]
        assert fits([m.copy().apply_translation([0,-pin.centroid[1],0]) for m in (cheek,pin,stay)])
        assert np.allclose(stay.vertices[stay.vertices[:,0]>3].mean(0),rib.centroid)
        assert np.allclose(abs(stay.vertices[:,2]),.11)
        assert cheek.bounds[0,0]>.73
        assert np.allclose(pin.centroid,[1.6,34-15*np.sin(angle),0])


def test_runner_seam():
    m = next(fork(.32))[1]
    v = m.vertices
    flank = v[np.isclose(v[:,2],v[:,0]*np.tan(PITCH/2))]
    assert len(flank)>12
    assert np.allclose(flank[:,0]+1j*flank[:,2],(flank[:,0]-1j*flank[:,2])*np.exp(1j*PITCH))


def test_palace():
    c = Counter(role for role,m in builder('tottori_kasa')())
    assert (c['mast'],c['fork'],c['stay'],c['rib'],c['seat'],c['board'])==(19,304,304,304,4788,5700)
