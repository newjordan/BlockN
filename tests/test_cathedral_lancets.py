import numpy as np
import pytest
import trimesh
from core.architecture import BuildRequest
from core.architecture.cathedral import Cathedral, pointed_arc


def covered(parts, target):
    moments = np.zeros(3)
    for mesh in parts:
        if not mesh.is_volume:
            return False
        moments += mesh.volume/mesh.extents[0]*np.r_[1,mesh.center_mass[1:]]
    return np.allclose(moments,target,atol=1e-6)


@pytest.mark.parametrize('lights', [2,3])
@pytest.mark.parametrize('detail', ['concept','presentation'])
def test_lancet(lights, detail):
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail=detail))
    c.window('clerestory_frame',0,0,0,2.7,6.5,.28,np.pi/2,lights)
    parts = []
    for p in c.placements:
        if p.parameters.get('register') != 'lancet':
            continue
        if 'vertices' in p.parameters:
            v = np.array(p.parameters['vertices'])*p.dimensions+p.position
            mesh = trimesh.Trimesh(v,p.parameters['faces'])
        else:
            mesh = trimesh.creation.box(p.dimensions).apply_translation(p.position)
        parts.append((p.role,mesh))
    a = 1.35-c.t*.44
    arc = pointed_arc(a,1.35*1.58-c.t*.44,c.segments)+[0,6.5-1.35*1.58]
    target = [np.trapezoid(arc[:,1],arc[:,0]),np.trapezoid(arc[:,1]**2/2,arc[:,0]),0]
    # Integrate the first moment exactly along each straight chord.
    target[1] -= np.sum(np.diff(arc[:,0])*np.diff(arc[:,1])**2)/12
    meshes = [m for _,m in parts]
    assert covered(meshes,target)
    for role in ('facade_mullion','window_tracery','glazing'):
        i = next(i for i,(r,m) in enumerate(parts) if r==role)
        assert not covered(meshes[:i]+meshes[i+1:],target)
        moved = meshes.copy()
        moved[i] = moved[i].copy().apply_translation([0,0,.25])
        assert not covered(moved,target)
