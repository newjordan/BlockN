"""Follow actual bed vertices across the two arches and down both piers."""
import numpy as np
import pytest

from core.architecture.cathedral import ARCHITECT, Cathedral, BuildDocument, BuildRequest
from core.architecture.compiler import compile_document


def continuous(blocks, c, sign):
    def column(role, x, bottom, top):
        for b in blocks:
            if b.parameters['component_role'] != role:
                continue
            lo, hi = b.mesh.bounds
            if lo[0] < x < hi[0] and lo[1] <= bottom+1e-5:
                bottom = max(bottom, hi[1])
        return bottom >= top-1e-5

    spring = c.b+c.h*.158
    if not (column('nave_pier', sign*c.n, c.b, spring) and
            column('wall_spandrel', sign*c.n, spring, c.eave) and
            column('buttress_pier', sign*c.outer*1.2, c.b, c.b+c.h*.31)):
        return False
    for level in (0, 1):
        ring = [b.mesh for b in blocks if b.parameters.get('level') == level
                and b.parameters['component_role'] == 'flying_buttress']
        if not ring:
            return False
        for a, b in zip(ring, ring[1:]):
            delta = a.vertices[:, None, :] - b.vertices[None, :, :]
            if (np.linalg.norm(delta, axis=2).min(axis=1) < 1e-5).sum() != 4:
                return False
        for mesh, role, direction in ((ring[0], 'wall_spandrel', -sign),
                                      (ring[-1], 'buttress_pier', sign)):
            x = direction * max(direction*mesh.vertices[:, 0])
            for v in mesh.vertices[np.isclose(mesh.vertices[:, 0], x)]:
                if not any(b.parameters['component_role'] == role and
                           np.all(b.mesh.bounds[0]-1e-5 <= v) and np.all(v <= b.mesh.bounds[1]+1e-5)
                           for b in blocks):
                    return False
    return True


@pytest.mark.parametrize('sign', [-1, 1])
def test_flyer_beds(sign):
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept'))
    c.pier(sign*c.n, 0, c.b, c.h*.158)
    c.buttress(sign*c.n, 0, sign)
    blocks = compile_document(BuildDocument(ARCHITECT, c.request, c.placements)).scene.blocks
    assert continuous(blocks, c, sign)
    for role in ('nave_pier', 'wall_spandrel', 'buttress_pier', 'flying_buttress'):
        group = [b for b in blocks if b.parameters['component_role'] == role]
        if role == 'flying_buttress':
            assert all(b.mesh.is_volume and b.mesh.extents[1] <= .8 for b in group)
        victim = group[len(group)//2]
        assert not continuous([b for b in blocks if b is not victim], c, sign)


def test_reloaded_flyer_chains():
    import trimesh
    from scripts.cathedral_plates import OUT

    path = OUT / 'flyers.glb'
    if not path.exists():
        pytest.skip('generate with python -m scripts.flyer_plates')
    scene = trimesh.load_scene(path, process=False)
    rings = []
    for node in sorted(scene.graph.nodes_geometry):
        if not node.startswith('cathedral.flying_buttress.'):
            continue
        matrix, key = scene.graph[node]
        vertices = np.unique(trimesh.transform_points(scene.geometry[key].vertices, matrix), axis=0)
        if vertices[:, 2].mean() >= 19.2:
            continue  # radial chevet
        if rings:
            delta = rings[-1][-1][:, None, :] - vertices[None, :, :]
            if (np.linalg.norm(delta, axis=2).min(axis=1) < 1e-5).sum() == 4:
                rings[-1].append(vertices)
                continue
        rings.append([vertices])
    assert len(rings) == 36
    for ring in rings:
        x = abs(np.concatenate(ring)[:, 0])
        assert [x.min(), x.max()] == pytest.approx([5.4976, 12.0544], abs=1e-5)


def covered(ring, caps):
    # At every voussoir joint a single saddle must straddle the seam
    # and bear on the extrados on both edges of the overhang.
    for left,right in zip(ring,ring[1:]):
        delta = left.vertices[:,None,:]-right.vertices[None,:,:]
        shared = left.vertices[np.linalg.norm(delta,axis=2).min(axis=1)<1e-5]
        x,y,_ = shared[shared[:,1].argmax()]
        if not any(m.bounds[0,0]<x-1e-5 and m.bounds[1,0]>x+1e-5 and
                   all(any(np.allclose(v[:2],(x,y)) and sign*v[2]>left.bounds[1,2]
                           for v in m.vertices) for sign in (-1,1)) for m in caps):
            return False
    return True


@pytest.mark.parametrize('sign', [-1,1])
def test_bonded_saddles(sign):
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept'))
    c.buttress(sign*c.n,0,sign)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    for level in (0,1):
        def group(role):
            meshes = [b.mesh for b in blocks if b.parameters.get('level')==level
                      and b.parameters['component_role']==role]
            return sorted(meshes,key=lambda m:m.bounds[0,0])
        ring,caps = group('flying_buttress'),group('buttress_cap')
        assert 0<len(caps)<len(ring) and all(m.is_volume for m in caps)
        assert covered(ring,caps)
        removed = caps.pop(len(caps)//2)
        assert not covered(ring,caps)
        removed.apply_translation([0,.12,0])
        assert not covered(ring,caps+[removed])
