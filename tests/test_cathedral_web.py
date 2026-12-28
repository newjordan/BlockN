"""Inspect the soffit independently of stone order and metadata."""
import numpy as np
import pytest

from core.architecture.cathedral import pointed_arc
from core.architecture.ribvault import web_courses


def sealed(meshes, width, length):
    # Every downward face must tile the bay in plan. Count only exposed
    # intrados triangles (side joints may lean towards the spring).
    area = 0
    for m in meshes:
        if not m.is_volume:
            return False
        # Exclude the inclined outer bed by identifying the two lower
        # vertices at each end of the intrados from the mesh layout.
        if len(m.vertices) == 8 and any(6 in f and 0 in f for f in m.faces):
            faces = m.faces[np.isin(m.faces,[0,1,2,6]).all(axis=1)]
        else:
            faces = m.faces[(m.faces < 4).all(axis=1)]
        a,b,c = m.vertices[faces][:,:,[0,2]].transpose(1,0,2)
        area += abs(np.linalg.det(np.stack((b-a,c-a), axis=1))).sum()/2
    return abs(area-width*length) < 1e-7


@pytest.mark.parametrize('length,segments', [(3.3792,8), (8.16,14)])
def test_web_courses(length, segments):
    half = 5.184
    arc = pointed_arc(half, 12.25, segments)
    profile = [(1+x/half, y) for x,y in arc[:segments+1]]
    stones = [m for _,m in web_courses(profile, half, 0, length, .14)]
    assert sealed(stones, 2*half, length)
    assert np.all(np.max([m.extents for m in stones],axis=0) <= np.array([1.6,.8,1.6])+1e-6)
    for i in (0,len(stones)//2,-1):
        assert not sealed([m for m in stones if m is not stones[i]], 2*half, length)


def test_exported_web_solids():
    import trimesh
    from scripts.cathedral_plates import OUT

    path = OUT / 'web.glb'
    if not path.exists():
        pytest.skip('generate with python -m scripts.web_plates')
    scene = trimesh.load_scene(path, process=False)
    nodes = [n for n in scene.graph.nodes_geometry if n.startswith('cathedral.vault_web.')]
    assert len(nodes) == 3136
    for node in nodes:
        matrix, key = scene.graph[node]
        mesh = scene.geometry[key].copy().apply_transform(matrix)
        mesh.merge_vertices(merge_norm=True, merge_tex=True)
        assert mesh.is_volume, node
