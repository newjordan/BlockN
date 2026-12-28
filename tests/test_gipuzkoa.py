from collections import Counter
from math import tau
import numpy as np
import pytest
from trimesh.transformations import rotation_matrix
from core.architecture.gipuzkoa import press, LEAD, N
from core.architecture.timber_monuments import builder


def joint():
    stream = press()
    return [next(stream)[1].apply_translation([-6,-6,0]) for _ in range(3)]


def fits(parts):
    for i,m in enumerate(parts):
        x,y,z = m.vertices.T
        r = np.hypot(x,z)
        face = (r>.2)&(r<.8)
        phase = y/LEAD-np.arctan2(z,x)/tau
        depth = .36*np.abs(phase%1-.5)
        if not np.allclose((r+depth)[face],.552 if i else .54):
            return False
    return True


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(index,shift):
    parts = joint()
    assert fits(parts)
    parts[index].apply_translation(shift)
    assert not fits(parts)


def test_mesh_engagement():
    screw,a,b = joint()
    assert all(m.is_volume for m in (screw,a,b))
    bore = np.vstack([m.vertices[:33*9] for m in (a,b)])
    for step in range(-N,N+1):
        t = step/N
        m = screw.copy().apply_transform(rotation_matrix(-tau*t,[0,1,0]))
        m.apply_translation([0,t*LEAD,0])
        assert fits([m,a,b])
        x,y,z = bore.T
        idx = np.rint((y/LEAD-t+3)*N).astype(int)*N
        idx += np.rint((np.arctan2(z,x)/tau-t)*N).astype(int)%N
        assert np.allclose(np.linalg.norm(m.vertices[idx]-bore,axis=1),.012)


def test_guild():
    c = Counter(role for role,m in builder('gipuzkoa')())
    assert c['near']==c['far']==c['spindle']==c['beam']==34
    assert c['post']==146 and c['purlin']==75
    assert c['clay']+c['rust']+c['ochre']==43520
