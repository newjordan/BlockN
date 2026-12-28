from collections import Counter
import numpy as np
import pytest
from core.architecture.makale import rack, Z
from core.architecture.timber_monuments import builder


def fitted(parts):
    trunk,fork,tongue,pin = parts
    def corner(m,x,y,z):
        return np.any(np.all(np.isclose(m.vertices,[x,y,z]),axis=1))
    for k,z in enumerate(Z):
        for m in ([trunk] if k in (0,5) else [fork,trunk if k in (1,4) else tongue]):
            for sign in (-1,1):
                if not corner(m,.09,2+.09*sign,z) or not corner(m,-.09,2+.09*sign,z):
                    return False
    if fork.bounds[0,0]!=-1 or tongue.bounds[1,0]!=1:
        return False
    return np.allclose(pin.bounds,[[-.09,1.91,-.7],[.09,2.09,.7]])


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(index,delta):
    parts = [m for _,m in rack((2,))]
    assert fitted(parts)
    parts[index].apply_translation(delta)
    assert not fitted(parts)


def test_comb():
    parts = [m for _,m in rack()]
    assert all(m.is_volume for m in parts)
    trunk = parts[0]
    assert sum(m.volume for m in parts)==pytest.approx(trunk.extents[1]+10*(.58+.4*.18**2))
    # Measure finger perimeters off the bolt axis, independent of cutting grid.
    from trimesh.intersections import mesh_plane
    for m,n in zip(parts[1:3],(2,1)):
        edges = mesh_plane(m,[1,0,0],[.2,0,0])
        assert np.linalg.norm(edges[:,0]-edges[:,1],axis=1).sum()==pytest.approx(n*2*(.2+.58))
    parts[1].apply_transform(np.diag([-1,1,1,1]))
    assert not fitted(parts[:4])


def test_avenue():
    c = Counter(r for r,_ in builder('makale')())
    assert c['trunk']==11 and c['bolt']==c['fork']==c['tongue']==110
    assert c['tip']==1320 and c['stilt']==385 and c['reed']+c['straw']==36960
