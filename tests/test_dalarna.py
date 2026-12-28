from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.dalarna import bearing, pole
from core.architecture.timber_monuments import builder


def fitted(parts):
    def has(m,p):
        return np.any(np.all(np.isclose(m.vertices,p),axis=1))
    for d,dog in zip((-.54,.54),parts[2:]):
        for x,z in product((-.08,.08),(d-.08,d+.08)):
            for m,ys in zip([*parts[:2],dog],[(-.56,0),(0,.56),(-.56,.72)]):
                if not all(has(m,[x,y,z]) for y in ys):
                    return False
    return all(has(m,[x,s*.26*np.sin(a),.26*np.cos(a)])
               for m,s in zip(parts,(-1,1)) for x in (-.36,.36)
               for a in np.linspace(0,np.pi,17))


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('delta',np.vstack((np.eye(3),-np.eye(3)))*.02)
def test_damage(index,delta):
    parts = [m for _,m in bearing()]
    assert fitted(parts)
    parts[index].apply_translation(delta)
    assert not fitted(parts)


def test_bearing():
    parts = [m for _,m in bearing()]
    assert all(m.is_volume for m in parts)
    bore = 16*.26**2*np.sin(np.pi/16)
    assert np.isclose(sum(m.volume for m in parts),.72*(1.12*1.6-bore)+2*.16**3)
    parts[0].vertices[:,1] *= .99
    assert not fitted(parts)


def test_raising():
    normals = np.arange(32)*np.pi/16+np.pi/32
    for a in np.linspace(0,np.pi/2,91):
        for role,m in pole(44,a):
            assert m.bounds[0,1]>=0
            if role=='journal':
                yz = m.vertices[:,1:]-[3,0]
                assert (yz @ [np.sin(normals),np.cos(normals)]).max()<.26*np.cos(np.pi/32)
    counts = Counter(role for role,m in builder('dalarna')())
    assert counts['journal']==counts['seat']==counts['cap']==10
    assert counts['dog']==20 and counts['step']==432
    assert counts['shingle']+counts['pine']==31104
