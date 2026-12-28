from collections import Counter
import numpy as np
import pytest
from core.architecture.shibata import ridge_lock, tiles
from core.architecture.timber_monuments import builder


def seated(parts):
    beam,spur,key = parts
    x,y,z = beam.vertices.T
    hole = (abs(x)<1)&(abs(y)<.3)
    if not np.allclose(np.abs(beam.vertices[hole]).max(0),[.14,.21,.32]):
        return False
    shoulder = spur.vertices[np.abs(spur.vertices[:,0])>.2]
    if not np.isclose(shoulder[:,2].min(),.32):
        return False
    for m in (spur,key):
        x,y,z = m.vertices.T
        ramp = (z<-.4)&(z>-.8)&(abs(y)<.15)
        if ramp.sum()!=4 or not np.allclose(z[ramp],-.59+.14*x[ramp]):
            return False
        if not np.allclose(abs(y[ramp]),.09):
            return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('member',range(3))
def test_damage(axis,member):
    parts = [m for _,m in ridge_lock()]
    assert seated(parts)
    parts[member].apply_translation(.03*axis)
    assert not seated(parts)


def test_tusk():
    beam,spur,key = [m for _,m in ridge_lock()]
    assert beam.volume==pytest.approx(.64*(16*.72-.28*.42))
    assert spur.volume==pytest.approx(.64*.72*6.68+.28*(1.18*.42-.27*.18))
    assert key.volume==pytest.approx(1.3*.18*.27)
    x,y,z = key.vertices.T
    for travel in np.linspace(0,.79,80):
        ramp = z<-.4
        assert np.all(z[ramp]>=-.59+.14*(x[ramp]-travel)-1e-10)
        assert z.max()<=beam.bounds[0,2]


def test_valleys():
    seams = Counter()
    volume = 0
    for role,m in tiles():
        if role=='kawara':
            volume += m.volume
            for x,y,z in m.vertices:
                if z>0 and abs(x)==z:
                    seams[x,y,z]+=1
    assert volume==pytest.approx(180*.13)
    assert len(seams)==160 and Counter(seams.values())=={4:156,2:4}


def test_turret():
    c = Counter(role for role,_ in builder('shibata')())
    assert c['ridge']==3 and c['shachi']==48 and c['tread']==60
    assert c['kawara']==25344 and c['valley']==80 and c['kusabi']==48
