from collections import Counter
import numpy as np
import pytest
from core.architecture.erzgebirge import vane, wheel, procession, turn, BAY
from core.architecture.timber_monuments import builder


def audit(parts,a):
    hub,spar,pin = parts
    for m in parts:
        assert m.is_volume
        m.apply_transform(turn(-a))
        m.vertices[:,1] -= 44+.54*m.vertices[:,0]
    assert np.allclose(hub.bounds,[[-.4,-.53,1.6],[.4,.53,3]])
    assert np.allclose(spar.bounds,[[-.18,-.14,1.85],[.18,.14,16]])
    assert np.allclose(pin.bounds,[[-.07,-.69,2.36],[.07,.69,2.5]])
    for m in (hub,spar):
        for x,_,z in pin.vertices:
            for y in m.bounds[:,1]:
                assert np.min(np.linalg.norm(m.vertices-[x,y,z],axis=1))<1e-8
    assert sum(m.volume for m in parts)==pytest.approx(.8*1.06*1.4+.36*.28*13+.14**2*.32)


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('a',[0,.34,2.6,5.7])
def test_shift(axis,index,a):
    parts = [m.apply_transform(turn(a)) for _,m in list(vane())[:3]]
    audit([m.copy() for m in parts],a)
    parts[index].apply_translation(.025*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        audit(parts,a)


def test_sweep():
    for r in np.arange(6,17,2.5):
        vertices = np.vstack([m.vertices for _,m in procession(r)])
        for phase in np.linspace(0,2*BAY,41):
            x,y,z = turn(phase)[:3,:3]@vertices.T
            assert np.hypot(x,z).max() < (r+.5)*np.cos(BAY/2)
            assert (x*np.sin(phase)+z*np.cos(phase)).min()==pytest.approx(1.6)
    for _,m in wheel(vane(),1):
        x,y,z = m.vertices.T
        assert (abs(x)<z*np.tan(BAY)).all() and y.min()>41.4


def test_pyramid():
    c = Counter(role for role,_ in builder('erzgebirge')(.21))
    assert c['hub']==c['pin']==c['tongue']==12
    assert c['spoke']==c['face']==60 and c['candle']==120
    assert c['post']==240 and c['rafter']==c['shingle']+c['frost']==14400
