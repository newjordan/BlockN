from collections import Counter
from itertools import islice
import numpy as np
import pytest
from core.architecture import hoshimi as h
from core.architecture.timber_monuments import builder


def seated(parts):
    wheel,axle,cheek,stub,key = parts[:5]
    def through(socket,stock,axes):
        return socket.euler_number==0 and all(
            np.isclose(socket.vertices[:,axes],v).all(1).any()
            for v in stock.bounding_box.vertices[:,axes])
    return (through(cheek,stub,[0,1]) and through(stub,key,[1,2]) and
            np.isclose(key.bounds[0,2],cheek.bounds[1,2]) and
            np.isclose(stub.bounds[0,2],axle.bounds[1,2]) and
            np.allclose(wheel.centroid,axle.centroid) and
            np.allclose(axle.centroid,[0,0,0]))


@pytest.mark.parametrize('i',range(5))
def test_damage(i):
    parts = [m for _,m in h.truck()]
    del parts[2:5]  # inspect positive-Z end
    assert seated(parts)
    parts[i].apply_translation([.08,.08,0])
    assert not seated(parts)


@pytest.mark.parametrize('angle',[0,.5,15,31,89,120,180,271,359])
def test_track(angle):
    wheels = [m for r,m in h.turn(islice(h.vault(angle),120),np.radians(angle)) if r=='wheel']
    assert len(wheels)==15
    for m in wheels:
        x,y,z = m.centroid
        assert np.isclose(np.hypot(x,z),20)
        assert 36.6-1e-9 <= m.bounds[0,1] <= 36.60035
        radii = np.linalg.norm(m.vertices[:,[0,2]],axis=1)
        assert radii.min()>19.54 and radii.max()<20.46*np.cos(np.radians(.5))


def test_precinct():
    c = Counter(r for r,m in builder('hoshimi')())
    assert c['track']==360 and c['wheel']==30 and c['cotter']==60
    assert c['rib']==c['copper']==5400 and c['degree']==360
    assert c.total()>33000
