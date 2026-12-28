from collections import Counter
import numpy as np
import pytest
from core.architecture.paro import console
from core.architecture.timber_monuments import builder


def registered(parts):
    for j,m in enumerate(parts[:3]):
        x,y,z = m.vertices.T
        bore = (z<0)&(z>-1)&(abs(x)<.2)
        if not (bore.any() and np.allclose(abs(x[bore]),.1) and
                np.allclose(abs(z[bore]+.5),.1) and np.isclose(y.min(),.5*j-1.5)):
            return False
    return np.allclose(parts[3].bounds,[[-.1,-1.68,-.6],[.1,.16,-.4]])


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(4))
def test_damage(index,axis):
    parts = [m for _,m in console()]
    assert registered(parts)
    parts[index].apply_translation(axis*.02)
    assert not registered(parts)


def test_hooks():
    parts = [m for _,m in console()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.6*.5*(4.2+5+6)+.04*.34)
    for j in range(2):
        for rise,width in [(.06,.2),(.18,.6)]:
            for m in parts[j:j+2]:
                section = m.section([0,1,0],[0,-1+.5*j+rise,0])
                z = section.vertices[abs(section.vertices[:,0])<.29,2]
                edges = np.unique(z[(z>0)&(z<1.8)].round(6))
                assert np.allclose(edges[:2],.6+.8*j+np.array([-1,1])*width/2)


def test_retreat():
    n = Counter(r for r,_ in builder('paro')())
    assert n['heel']==n['knuckle']==n['reach']==n['drift']==54
    assert n['tread']==320 and n['altar']==6 and n['kawara']==3*16*2*(68+40+27+16)
