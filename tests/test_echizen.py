from collections import Counter
import numpy as np
import pytest
import trimesh
from core.architecture import echizen, washi
from core.architecture.timber_monuments import builder


def locked(parts, angle):
    inverse = trimesh.transformations.rotation_matrix(-angle,[0,0,1],[1.8,4,0])
    stock = [trimesh.transform_points(m.vertices,inverse) for _,m in parts]
    helve,nose,left,right,head,tenon,a,b,cap,key = stock
    def span(m,i):
        return np.array([m[:,i].min(),m[:,i].max()])
    # Register the socket to the arm, then compare both bearing planes of the key.
    return (np.allclose(span(helve,0),[-1,4.46]) and
            np.allclose(span(tenon,0),[helve[:,0].max(),nose[:,0].min()]) and
            np.allclose(span(tenon,2),[left[:,2].max(),right[:,2].min()]) and
            np.allclose(span(tenon,1),[head[:,1].max(),key[:,1].min()]) and
            np.allclose(span(key,0),[a[:,0].max(),b[:,0].min()]) and
            np.allclose(span(cap,0),span(key,0)) and
            np.allclose(span(cap,2),span(tenon,2)) and
            np.allclose([m[:,1].min() for m in (a,b,key)],[helve[:,1].max()]*3) and
            np.isclose(min(cap[:,1]-.1*cap[:,2]),max(key[:,1]-.1*key[:,2])))


@pytest.mark.parametrize('phase',[0,4.7])
@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('part',[8,9])
def test_wedge_damage(phase,axis,part):
    angle = washi.lift(phase)
    parts = list(echizen.stamp(angle))
    assert locked(parts,angle) and all(m.is_volume for _,m in parts)
    parts[part][1].apply_translation(.025*axis)
    assert not locked(parts,angle)


def test_revolution():
    heights = []
    for t in np.linspace(0,2*np.pi,73):
        arm = dict(echizen.stamp(washi.lift(t)))
        up = max(arm['helve'].face_normals,key=lambda n:n[1])
        tappet = dict(washi.hammer(t))['tappet']
        gap = tappet.centroid@up-.09-max(arm['helve'].vertices@up)
        heights.append(arm['pestle'].bounds[0,1]-2)
        assert abs(min(gap,heights[-1]))<1e-7
    assert max(heights)>.5


def test_mill():
    c = Counter(r for r,m in builder('echizen')())
    assert c['pestle']==c['kusabi']==c['tappet']==20
    assert c['stave']==1440 and c['hoop']==90 and c['kozo']==630
    assert c['sheet']==1680 and c['kawara']==10368
