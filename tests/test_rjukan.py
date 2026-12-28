from collections import Counter
from math import pi, tan
import numpy as np
import pytest
from core.architecture.rjukan import coupling, barrel, bent, depth
from core.architecture.timber_monuments import builder


def seated(parts):
    left,fixed,right,slider,shell = parts[:5]
    for m in parts[:5]:
        x,y,z = m.vertices.T
        if not np.allclose(abs(z),y*tan(pi/24)):
            return False
    for beam,key in [(left,fixed),(right,slider)]:
        x,y,z = beam.vertices.T
        slot = x[np.isclose(y,1.67)]
        if not np.allclose(key.bounds[:,:2],[[slot.min(),1.67],[slot.max(),1.86]]):
            return False
    x,y,z = shell.vertices.T
    stops = np.unique(x[np.isclose(y,1.86)])
    return (np.allclose(fixed.bounds[:,0],stops[:2]) and
            slider.bounds[0,0]>=stops[2]-1e-9 and slider.bounds[1,0]<=stops[3]+1e-9)


@pytest.mark.parametrize('i',range(5))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,axis):
    parts = [m for _,m in coupling()]
    assert seated(parts)
    parts[i].apply_translation(.03*axis)
    assert not seated(parts)


def test_stroke():
    for d in np.linspace(-.06,.06,61):
        p = [m for _,m in coupling(d)]
        assert seated(p)
        assert p[2].bounds[0,0]-p[0].bounds[1,0]==pytest.approx(.2+d)
    for d in (-.061,.061):
        with pytest.raises(ValueError):
            list(coupling(d))


def test_ring_closure():
    beams = [m for r,m in barrel() if r=='stave'][::2]
    for a,b in zip(beams,beams[1:]+beams[:1]):
        dist = np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)
        assert (dist.min(1)<1e-8).sum()==8


def test_trestles():
    for i in range(-12,13):
        groups = list(bent(i))
        for role,m in groups:
            if role=='mast':
                np.testing.assert_allclose(m.bounds[:,1],[-1-5*depth(i),-1])
            if role=='cap':
                np.testing.assert_allclose(m.bounds[:,1],[-1,-.5])
            if role=='girder':
                np.testing.assert_allclose(m.bounds[:,1],[-.5,-.16])


def test_crossing():
    c = Counter(r for r,_ in builder('rjukan')())
    assert c['mast']==125 and c['cap']==25 and c['board']==720
    assert c['stave']==c['feather']==2304 and c['sleeve']==1152
    assert c['hoop']==8064 and c['saddle']==96
