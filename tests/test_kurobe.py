from collections import Counter
import numpy as np
import pytest
from core.architecture.kurobe import coupling, trestle
from core.architecture.timber_monuments import builder


def locked(parts):
    # Both face pairs must meet at hook returns and at the shared draw slot.
    for west,east in (parts[:2],parts[2:4]):
        d = np.linalg.norm(west.vertices[:,None]-east.vertices,axis=2)
        if (d.min(1)<1e-8).sum()!=28:
            return False
    low,high = parts[-2:]
    d = np.linalg.norm(low.vertices[:,None]-high.vertices,axis=2)
    return (d.min(1)<1e-8).sum()==4


@pytest.mark.parametrize('i',range(6))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,axis):
    parts = [m for _,m in coupling()]
    assert locked(parts)
    parts[i].apply_translation(.035*axis)
    assert not locked(parts)


def test_common_key():
    parts = [m for _,m in coupling()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts[:4])==pytest.approx(2*.44*(20-.36**2))
    assert sum(m.volume for m in parts[4:])==pytest.approx(1.88*.36**2)
    for i,m in enumerate(parts[:4]):
        slot = m.vertices[np.isclose(abs(m.vertices[:,0]),.18)]
        np.testing.assert_allclose(slot[:,1].min(),-.18 if not i%2 else 0)
        np.testing.assert_allclose(slot[:,1].max(),.18 if i%2 else 0)
        assert np.max(abs(slot[:,2]))<.94
    for m in parts[4:]:
        np.testing.assert_allclose(m.bounds[:,0],[-.18,.18])
        v = m.vertices[abs(m.vertices[:,1])<.18]
        np.testing.assert_allclose(v[:,1],v[:,2]/9.4)


def test_cantilever_bearings():
    frame = list(trestle(36))
    for role,m in frame:
        if role not in ('arm','saddle','outrigger','board'):
            continue
        supports = [p for _,p in frame if abs(p.bounds[1,1]-m.bounds[0,1])<1e-8 and
                    np.all(np.minimum(p.bounds[1],m.bounds[1])[[0,2]] >
                           np.maximum(p.bounds[0],m.bounds[0])[[0,2]])]
        assert len(supports)>=2


def test_crossing():
    c = Counter(r for r,_ in builder('kurobe')())
    assert c['arm']==96 and c['mast']==48 and c['saddle']==60
    assert c['west']==c['east']==30 and c['lower']==c['upper']==15
    assert c['board']==456 and c['ring']==54 and c['kusabi']==48
    assert c['kawara']==48*(6*36+4*27)
