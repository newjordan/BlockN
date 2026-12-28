from collections import Counter
import numpy as np
import pytest
from core.architecture.ambositra import fan
from core.architecture.timber_monuments import builder


def seated(parts):
    socket,*rays,key = parts
    # Every inboard ray corner must coincide with the cheek cutting grid.
    for ray in rays:
        for p in ray.vertices[ray.vertices[:,0]<2]:
            if np.linalg.norm(socket.vertices-p,axis=1).min()>1e-8:
                return False
    for m in [socket,*rays]:
        v = m.vertices
        bore = v[(v[:,0]>1)&(v[:,0]<1.5)&(v[:,1]>-.6)&(v[:,1]<-.1)]
        if not np.allclose(bore[:,1],np.where(bore[:,1]<-.35,-.45,-.2+.065*bore[:,2])):
            return False
        for p in bore:
            if np.min(abs(key.vertices[:,0]-p[0]))>1e-8:
                return False
    v = key.vertices
    return np.allclose(v[:,1],np.where(v[:,1]<-.35,-.45,-.2+.065*v[:,2]))


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,delta):
    parts = [m for _,m in fan()]
    assert seated(parts)
    parts[index].apply_translation(.02*delta)
    assert not seated(parts)


def test_fan():
    socket,*rays,key = [m for _,m in fan()]
    assert [m.euler_number for m in [socket,*rays,key]]==[-6,0,0,0,2]
    envelope = .49*(1.7**2-.42**2)*.88 + .21*(3.05**2-1.7**2)*.63
    bore = .49*(1.36**2-1.12**2)*.25
    assert socket.volume+sum(m.volume for m in rays)==pytest.approx(envelope-bore)
    for d in np.linspace(0,1.7,69):
        moved = key.copy().apply_translation([0,0,d])
        top = moved.vertices[moved.vertices[:,1]>-.3]
        assert np.allclose(-.2+.065*top[:,2]-top[:,1],.065*d)
    assert moved.bounds[0,2]>1.36*.49


def test_palace():
    c = Counter(r for r,_ in builder('ambositra')())
    assert c['socket']==c['drift']==48 and c['ray']==144
    assert c['shingle']+c['ochre']==16704 and c['horn']==12
    assert c['lozenge']==5712 and c['tread']==300 and c['mast']==72
