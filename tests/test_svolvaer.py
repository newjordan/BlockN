from collections import Counter
import numpy as np
import pytest
from core.architecture.svolvaer import keel
from core.architecture.timber_monuments import builder


def fitted(parts):
    fore,aft,*pins = parts
    for z,pin in zip((-2,2),pins):
        if not np.allclose(pin.bounds,[[-.8,28.7,z-.1],[.8,28.9,z+.1]]):
            return False
        for m in (fore,aft):
            for x in (-.5,.5):
                for y in (28.7,28.9):
                    if not np.any(np.all(np.isclose(m.vertices,[x,y,z]),axis=1)):
                        return False
    return True


@pytest.mark.parametrize('i',range(4))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(i,delta):
    parts = [m for _,m in keel()]
    assert fitted(parts)
    parts[i].apply_translation(delta)
    assert not fitted(parts)


def inside(mesh,points):
    # Signed solid angle, independent of optional spatial index packages.
    rays = mesh.triangles[None]-points[:,None,None,:]
    rays /= np.linalg.norm(rays,axis=-1,keepdims=True)
    a,b,c = rays.transpose(2,0,1,3)
    angle = np.arctan2(np.linalg.det(rays),1+(a*b+b*c+c*a).sum(-1))
    return abs(angle.sum(1))>np.pi


def test_interlock():
    parts = [m for _,m in keel()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(64+.6*.04*2)
    # Each interior sample belongs to exactly one timber. Pulling horizontally
    # after unpinning still jams both hook shoulders; lifting clears them.
    a,b = parts[:2]
    grid = np.array([[.13,y,z] for y in np.arange(28.05,29.6,.1)
                     for z in np.arange(-3.45,3.5,.1)])
    assert np.all(sum(inside(m,grid).astype(int) for m in parts)==1)
    for dy,expected in [(0,True),(1,False)]:
        hit = inside(a,grid)&inside(b,grid-[0,dy,.3])
        assert bool(hit.any())==expected


def test_fleet():
    c = Counter(r for r,_ in builder('svolvaer')())
    assert c['rib']==2464 and c['pin']==14 and c['mast']==154
    assert c['copper']==6048 and c['pitch']+c['fir']+c['umber']==29568
