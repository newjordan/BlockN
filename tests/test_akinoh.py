from collections import Counter
import numpy as np
import pytest
from core.architecture.akinoh import cradle, stage
from core.architecture.timber_monuments import builder


def seated(parts):
    sill,left,a,right,b,jar = parts
    center = sill.bounds.mean(0)
    for stub,key in ((left,a),(right,b)):
        tenon = stub.vertices[np.isclose(stub.vertices[:,1],stub.bounds[1,1])]
        hole = sill.vertices[(abs(sill.vertices[:,0]-tenon[:,0].mean())<.15)& (abs(sill.vertices[:,2])<.2)&
                             np.isclose(sill.vertices[:,1],center[1]+.1)]
        if len(hole)!=4 or not np.allclose(hole.mean(0),tenon.mean(0)-[0,.24,0]):
            return False
        if not np.allclose(key.bounds.mean(0),hole.mean(0)+[0,.05,0]):
            return False
    return np.allclose(jar.bounds.mean(0)[[0,2]],center[[0,2]]) and np.isclose(jar.bounds[1,1],center[1]+.37)


@pytest.mark.parametrize('index',range(6))
@pytest.mark.parametrize('direction',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,direction):
    parts = [m for _,m in cradle()]
    assert seated(parts)
    parts[index].apply_translation(.05*direction)
    assert not seated(parts)


def test_socket_and_drop():
    sill,stub,key,*_ = [m for _,m in cradle()]
    assert sill.volume==pytest.approx(.2*(2*1.2-.84**2-2*.16*.2))
    assert stub.volume==pytest.approx(.34**2*3.4+.16*.2*.44-.08*.2*.1)
    assert key.volume==pytest.approx(.08*.1*.68)
    for depth in np.linspace(1,1.4,5):
        jar = list(cradle(depth))[-1][1]
        assert jar.is_volume
        r = np.linalg.norm(jar.vertices[:,[0,2]],axis=1)
        assert r[np.isclose(jar.vertices[:,1],-1.4)].max()==pytest.approx(.51)
        for lift in np.linspace(0,depth,71):
            inside = jar.vertices[:,1]+lift < -1.400001
            assert np.all(r[inside]<.42)


def test_precinct():
    parts = list(stage())
    bearings = [m for role,m in parts if role=='bearer']
    for role,m in parts:
        if role=='spring':
            for support in bearings:
                assert m.bounds[0,1]==support.bounds[1,1]
                assert m.bounds[0,2]<support.bounds[0,2]<support.bounds[1,2]<m.bounds[1,2]
    counts = Counter(role for role,_ in builder('akinoh')())
    assert counts['jar']==counts['sill']==25
    assert counts['stub']==counts['key']==50
    assert counts['spring']==21 and counts['walk']==120
    assert counts['kawara']>16000
