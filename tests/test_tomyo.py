from collections import Counter
import numpy as np
import pytest
from core.architecture import tomyo
from core.architecture.timber_monuments import builder


def seated(stock):
    pendant,left,right,key = stock
    if not np.allclose(pendant.bounds[:,0],[left.bounds[1,0],right.bounds[0,0]]):
        return False
    for m in stock[:3]:
        for p in m.vertices.reshape(2,8,3)[:,4:].reshape(-1,3):
            if not key.bounds[0,0]<p[0]<key.bounds[1,0]:
                return False
            u = (p[0]-key.bounds[0,0])/key.extents[0]
            ends = [key.vertices[key.vertices[:,0]==x,1:].max(0) for x in key.bounds[:,0]]
            if not np.allclose(abs(p[1:]-key.bounds.mean(0)[1:]),
                               ends[0]*(1-u)+ends[1]*u-key.bounds.mean(0)[1:]):
                return False
    return True


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',[1,2])
def test_displaced(part,axis):
    stock = [m for _,m in tomyo.fork(2,20,16.5,20.68)]
    assert seated(stock)
    stock[part].apply_translation(np.eye(3)[axis]*.03)
    assert not seated(stock)


@pytest.mark.parametrize('angle',np.linspace(0,np.pi/4,7))
def test_sweep(angle):
    stock = list(tomyo.rotor(angle))
    v = np.vstack([m.vertices for _,m in stock])
    assert 6.3<np.linalg.norm(v[:,[0,2]],axis=1).max()<6.72
    assert v[:,1].min()==pytest.approx(.8)


def test_temple():
    counts = Counter(r for r,m in builder('tomyo')())
    assert counts['pendant']==counts['lock']==48 and counts['cheekbeam']==96
    assert counts['tracery']==1920 and counts['picket']==480
    assert counts.total()>35000
    for role,m in tomyo.fork(2,20,16.5,20.68):
        if role=='cheekbeam':
            assert m.bounds[0,2]<-12.32 and m.bounds[1,2]==pytest.approx(-6.72)
            assert m.bounds[0,1]==pytest.approx(19.68)
