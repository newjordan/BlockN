from collections import Counter
import numpy as np
import pytest
from core.architecture.gondar_council import fork
from core.architecture.timber_monuments import builder


def fitted(parts):
    beam,stem,key = parts
    for z in (-.5,-.37,-.15,.15,.37,.5):
        for x in (-.12,.12):
            for y in (-.12,.12):
                for m in ([beam] if abs(z)==.5 else [beam,stem]):
                    if not np.any(np.all(np.isclose(m.vertices,[x*(1+.36*z),y,z]),axis=1)):
                        return False
    v = key.vertices
    return (np.allclose(abs(v[:,0]),.12*(1+.36*v[:,2])) and
            np.allclose(abs(v[:,1]),.12) and np.allclose(abs(v[:,2]),.76))


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.06)
def test_damage(index,shift):
    parts = [m for _,m in fork()]
    assert fitted(parts)
    parts[index].apply_translation(shift)
    assert not fitted(parts)


def test_drift_release():
    parts = [m for _,m in fork()]
    assert all(m.is_volume for m in parts)
    assert np.isclose(sum(m.volume for m in parts),2.6*.84+.84*.74*.52+.52*.24**2)
    key = parts[-1]
    for d in np.linspace(0,1.27,128):
        for z in np.linspace(-.5,.5,21):
            if z-d>=-.76:
                half = np.interp(z-d,key.bounds[:,2], sorted(set(abs(key.vertices[:,0]))))
                assert half <= .12*(1+.36*z)+1e-12
    assert key.bounds[0,2]+d>.5
    key.apply_transform(np.diag([-1,1,-1,1]))
    assert not fitted(parts)


def test_council():
    counts = Counter(r for r,m in builder('gondar_council')())
    assert counts['mast']==7 and counts['pier']==64
    assert counts['fork']==counts['beam']==counts['drift']==counts['post']==224
    assert counts['spoke']==448 and counts['reed']+counts['thatch']==21504
