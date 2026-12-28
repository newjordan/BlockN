from collections import Counter
from math import pi, cos, tan
import numpy as np
import pytest
from trimesh.transformations import rotation_matrix
from core.architecture.nagasaki_ryu import socket, swivel, nodes
from core.architecture.timber_monuments import builder


def fit(parts):
    cup,lip,band,ball,neck = [m for _,m in parts]
    for m,r,a,b in [(cup,.76,-.75,0),(lip,.76,0,.42),(band,.82,-.26,.26),(neck,.13,.51,1)]:
        assert np.allclose(m.bounds,[[-r,-r,a],[r,r,b]])
    assert np.allclose(np.linalg.norm(ball.vertices,axis=1),.54)
    # Facet planes of the concave turned seat clear even a smooth ball.
    for shell in [cup,lip]:
        dist = -(shell.triangles_center*shell.face_normals).sum(1)
        assert dist[dist>1e-7].min()>.54
    throat = lip.vertices[np.isclose(lip.vertices[:,2],.42)]
    assert np.linalg.norm(throat[:,:2],axis=1).min()<.40
    assert (ball.face_normals*ball.triangles_center).sum(1).min()>.40


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [*socket(),*swivel()]
    fit(parts)
    parts[index][1].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_articulation():
    for phase in range(-2,3):
        d = np.diff(nodes(0,phase),axis=0)
        d /= np.linalg.norm(d,axis=1)[:,None]
        assert (d[:-1]*d[1:]).sum(1).min()>cos(.3)
    lip = list(socket())[1][1]
    bore = np.linalg.norm(lip.vertices[:,:2],axis=1).min()*cos(pi/32)
    for a in np.linspace(-.3,.3,61):
        neck = list(swivel())[1][1].apply_transform(rotation_matrix(a,[0,1,0]))
        assert neck.bounds[0,2]>.42
        assert .42*tan(abs(a))+.13/cos(a)<bore


def test_palace():
    c = Counter(r for r,_ in builder('nagasaki_ryu')())
    assert c['cup']==c['lip']==c['ball']==c['band']==90
    assert c['hashira']==210 and c['kusabi']==420
    assert c['kawara']==50220
