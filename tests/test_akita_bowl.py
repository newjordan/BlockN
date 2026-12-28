from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.akita_bowl import coupling
from core.architecture.timber_monuments import builder


def fitted(parts):
    for sign,plug,key in [(-1,'heel','cross'),(1,'head','fore')]:
        for role,radii in [('sleeve',[.2,.35]),(plug,[.2]),(key,[.56])]:
            for r in radii:
                for x,y,z in product((-r,r),(.37,.53),(-.08,.08)):
                    pt = (x,-y,z) if sign<0 else (z,y,x)
                    if not np.any(np.all(np.isclose(parts[role].vertices,pt),axis=1)):
                        return False
    return True


@pytest.mark.parametrize('role',['sleeve','heel','head','cross','fore'])
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.05)
def test_damage(role,shift):
    parts = dict(coupling())
    assert fitted(parts)
    parts[role].apply_translation(shift)
    assert not fitted(parts)


def test_lock_sequence():
    parts = dict(coupling())
    assert all(m.is_volume for m in parts.values())
    assert np.isclose(sum(m.volume for m in parts.values()),.7**2*1.6+2*.42*.16**2)
    for axis,key,plug,direction in [(0,'cross','heel',-1),(2,'fore','head',1)]:
        pin = parts[key]
        assert pin.bounds[0,axis]<-.35 and pin.bounds[1,axis]>.35
        for d in np.linspace(0,.92,93):
            moved = pin.copy().apply_translation(np.eye(3)[axis]*d)
            assert np.allclose(moved.bounds[:,1], sorted([direction*.37,direction*.53]))
            assert np.allclose(moved.bounds[:,2-axis],[-.08,.08])
        assert moved.bounds[0,axis]>.35
        assert np.allclose(parts[plug].extents,[.4,.8,.4])
    parts['cross'],parts['fore'] = parts['fore'],parts['cross']
    assert not fitted(parts)


def test_bowl():
    counts = Counter(role for role,m in builder('akita_bowl')())
    assert counts['sleeve']==counts['fore']==counts['cross']==22
    assert counts['seal']==1056 and counts['seat']==3360
    assert counts['kawara']==16800 and counts['post']==240
    assert counts['step']==24*8+16*7+8*4
