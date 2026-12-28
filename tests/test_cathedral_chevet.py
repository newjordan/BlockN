import numpy as np
import pytest
from core.architecture.cathedral import ARCHITECT, BuildDocument, BuildRequest, Cathedral
from core.architecture.compiler import compile_document
from scripts.chevet_plates import passage


def bonded(ring):
    for a,b in zip(ring,ring[1:]):
        gaps = np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)
        if (gaps.min(axis=1)<1e-5).sum()!=4:
            return False
    return True


@pytest.mark.parametrize('sides',[5,7,9])
def test_chevet(sides):
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'apse_sides':sides}))
    c.hemicycle_arcade(np.linspace(0,np.pi,sides+1))
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    assert all(b.mesh.is_volume for b in blocks)
    for bay in range(sides):
        heads = [b for b in blocks if b.parameters.get('bay')==bay]
        assert np.isclose(max(b.mesh.bounds[1,1] for b in heads),c.aisle_h)
        ring = [b.mesh for b in heads if b.parameters['unit']!='haunch']
        assert bonded(ring)
        key = len(ring)//2
        assert not bonded(ring[:key]+ring[key+1:])
        ring[key].apply_translation([0,.2,0])
        assert not bonded(ring)
    for i in range(1,sides):
        stack = sorted([b.mesh for b in blocks if b.parameters.get('station')==i],
                       key=lambda m:m.bounds[0,1])
        def seated(pier):
            beds = [c.b]+[m.bounds[1,1] for m in pier]
            soles = [m.bounds[0,1] for m in pier]+[c.b+c.h*.158]
            return np.allclose(beds,soles)
        assert seated(stack) and not seated(stack[:-1])
        stack[2].apply_translation([0,.1,0])
        assert not seated(stack)


def test_ambulatory_damage():
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept'))
    c.foundation()
    c.apse()
    parts = [p for p in c.placements if p.position[1]<3 and p.position[2]>14]
    boxes = [b.mesh.bounds for b in compile_document(BuildDocument(ARCHITECT,c.request,parts)).scene.blocks]
    assert passage(boxes)
    assert not passage(boxes+[np.array([[-1,c.b,26],[1,3,27]])])
    assert not passage([b for b in boxes if b[1,2]<26 or b[0,2]>27])
