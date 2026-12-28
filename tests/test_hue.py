from collections import Counter
import numpy as np
import pytest
from core.architecture.hue import keo, vault
from core.architecture.timber_monuments import builder


def fitted(blade,post,key):
    # Interpolate the tapered pin at every cheek and tongue face.
    for x in (-.32,-.15,.15,.32):
        for p in key.vertices:
            if p[0]>0:
                continue
            q = key.vertices[(key.vertices[:,0]>0)&np.isclose(key.vertices[:,2],p[2])]
            if not len(q):
                return False
            end = q[np.argmin(abs(q[:,1]-p[1]))]
            corner = p+(end-p)*(x-p[0])/(end[0]-p[0])
            for mesh in ([blade,post] if abs(x)<.2 else [blade]):
                if not np.isclose(mesh.vertices,corner).all(1).any():
                    return False
    return True


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('station',[0,1])
def test_damage(part,axis,station):
    parts = list(keo())
    joint = [parts[0][1],*[m for r,m in parts[1+12*station:3+12*station]]]
    assert fitted(*joint)
    joint[part].apply_translation(.065*axis)
    assert not fitted(*joint)


def test_spring_and_crown():
    ribs = [m for r,m in vault() if r=='rib' and abs(m.centroid[0])<1]
    assert len(ribs)==24
    assert ribs[0].bounds[0,1]==pytest.approx(6.6)
    assert ribs[-1].bounds[0,1]==pytest.approx(6.6)
    assert max(m.bounds[1,1] for m in ribs)==pytest.approx(8.5)
    for a,b in zip(ribs,ribs[1:]):
        assert np.allclose(a.bounds[1,2],b.bounds[0,2])
        assert sum(np.isclose(b.vertices,p).all(1).any() for p in a.vertices)==4


def test_palace():
    counts = Counter(r for r,m in builder('hue')())
    assert counts['keo']==44 and counts['key']==88
    assert counts['kawara']==counts['roll']==9600
    assert counts['shell']==1920 and counts['rib']==264
    assert counts['scroll']==880
