from collections import Counter
from math import cos, sin, pi, floor
import numpy as np
import pytest
from core.architecture.akiyoshidai import pivot, STEP
from core.architecture.timber_monuments import builder


def seated(parts,a):
    axle,*cams,left,right,yoke,sleeve = parts
    if not np.allclose(axle.bounds.mean(0),[0,4,0]):
        return False
    for m in (yoke,sleeve):
        if not np.allclose(m.vertices[:,[0,2]].mean(0),0):
            return False
    if not np.isclose(yoke.bounds[1,1],sleeve.bounds[0,1]):
        return False
    for shoe,b in [(left,a),(right,a+pi)]:
        v = shoe.vertices
        tip = v[v[:,1].argmin()]
        if not np.allclose(tip[[0,2]],.6*np.array([cos(b),sin(b)])):
            return False
        if not np.isclose(v[:,1].max(),yoke.bounds[0,1]):
            return False
        # Independently recover the actual load face and test tip containment.
        cam = cams[floor(b/STEP)%48]
        faces = cam.triangles[cam.face_normals[:,1]>.5]
        if not any(np.linalg.norm(np.cross(f[1]-f[0],f[2]-f[0]))>0 and
                   np.allclose(sum(np.linalg.norm(np.cross(p-tip,q-tip)) for p,q in zip(f,np.roll(f,1,0))),
                               np.linalg.norm(np.cross(f[1]-f[0],f[2]-f[0])),atol=1e-10,rtol=0)
                   for f in faces):
            return False
    return True


@pytest.mark.parametrize('index',[0,4,28,-4,-3,-2,-1])
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,delta):
    a = 3.5*STEP
    parts = [m for _,m in pivot(a)]
    assert seated(parts,a)
    parts[index].apply_translation(.025*delta)
    assert not seated(parts,a)


def test_revolution():
    heights = []
    for a in np.linspace(0,2*pi,193):
        parts = [m for _,m in pivot(a)]
        assert seated(parts,a)
        heights.append(parts[-1].bounds[0,1])
    assert np.ptp(heights)==pytest.approx(.32)
    assert np.allclose(heights[:97],heights[96:])


def test_arena():
    c = Counter(role for role,_ in builder('akiyoshidai')())
    assert c['shoe']==24 and c['cam']==576 and c['sleeve']==12
    assert c['kawara']==15264 and c['rafter']==6360
    assert c['mast']==78 and c['tread']==60 and c['bench']==300
