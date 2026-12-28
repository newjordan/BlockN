from collections import Counter
import numpy as np
import pytest
from core.architecture.zuraw import drive, brake, PITCH
from core.architecture.timber_monuments import builder


def fitted(parts):
    shaft,barrel,key = [m.vertices for m in parts]
    for host,h in [(shaft,.26),(barrel,.46)]:
        face = host[np.isclose(host[:,1],h)&np.isclose(abs(host[:,2]),.12)]
        seat = key[np.isclose(key[:,1],h)]
        if len(face)!=4 or len(seat)!=4 or not np.allclose(np.sort(face[:,2]),np.sort(seat[:,2])):
            return False
        if not np.isclose(face[:,0].mean(),seat[:,0].mean()):
            return False
    return True


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('delta',np.vstack((np.eye(3),-np.eye(3)))*.05)
def test_damage(part,delta):
    parts = [m for _,m in drive()]
    assert fitted(parts)
    parts[part].apply_translation(delta)
    assert not fitted(parts)


def test_keyway():
    shaft,barrel,key = [m for _,m in drive()]
    assert all(m.is_volume for m in (shaft,barrel,key))
    assert shaft.volume/3+barrel.volume+key.volume*4/4.6 == pytest.approx(4*1.2**2)


@pytest.mark.parametrize('step',range(32))
def test_index(step):
    parts = [m for _,m in brake(step)]
    for side in range(2):
        dog = parts[17*side+16]
        teeth = parts[17*side:17*side+16]
        if side!=step%2:
            assert dog.bounds[0,1]>max(m.bounds[1,1] for m in teeth)
            continue
        ramp = teeth[(-(step+side)//2)%16].vertices
        stop = teeth[(-(step+side)//2-1)%16].vertices
        assert np.allclose(stop[3,1:],[1.75,0])
        assert np.allclose(dog.vertices[0,1:],ramp[2,1:])
        assert np.allclose(dog.vertices[1,1:],ramp[2,1:]+.28/ramp[3,2]*(ramp[3,1:]-ramp[2,1:]))
        assert stop[3,0]<dog.bounds[0,0]<dog.bounds[1,0]<stop[7,0]


def test_gate():
    c = Counter(role for role,m in builder('zuraw')())
    assert c['tread']==192 and c['spoke']==48 and c['kawara']==24064
    assert c['tooth']==32 and c['dog']==2 and c['stave']==64


def test_staggered_roots():
    parts = [m for _,m in brake(0)]
    for start in (0,17):
        teeth = parts[start:start+16]
        assert all(m.is_volume for m in teeth)
        area = 8*1.3*1.75*np.sin(PITCH)-1.2**2
        assert sum(m.volume for m in teeth)==pytest.approx(.5*area)
