import numpy as np
import pytest
import trimesh
from core.architecture.cathedral import ARCHITECT, Cathedral, BuildDocument, BuildRequest
from core.architecture.compiler import compile_document
from core.architecture.rainways import flows


@pytest.mark.parametrize('side', [-1, 1])
def test_spillway(side):
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'rainways':True}))
    c.buttress(side*c.n, 0, side)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    soles = [b for b in blocks if b.parameters.get('register')=='invert']
    assert all(b.mesh.is_volume for b in soles)
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert flows(tri,c,0,side)
    for stone in (soles[len(soles)//2],soles[-1]):
        assert not flows(np.concatenate([b.mesh.triangles for b in blocks if b is not stone]),c,0,side)
        p = stone.mesh.bounds.mean(0)
        p[1] += .07
        plug = trimesh.creation.box([.15,.12,.14]).apply_translation(p)
        assert not flows(np.concatenate([tri,plug.triangles]),c,0,side)
