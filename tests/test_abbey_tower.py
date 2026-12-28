from core.architecture.abbey_tower import accessible, belfry, site
from core.architecture.cathedral import ARCHITECT, BuildDocument, BuildRequest, Cathedral
from core.architecture.compiler import compile_document


def test_belfry():
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'campanile':True}))
    belfry(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    bells = [b.mesh for b in blocks if b.parameters['component_role']=='bell']
    assert len(bells)==6 and all(m.is_volume for m in bells)
    boxes = [b.mesh.bounds for b in blocks]
    assert accessible(c,boxes)
    for step in (0,35,71):
        assert not accessible(c,[box for b,box in zip(blocks,boxes) if b.parameters.get('belfry_step')!=step])
    x,z = site(c)
    for u,y,v in [(0,1,-3.6),(0,5.4,-2.45),(1.6,14.5,3.6),(3.6,19.5,0)]:
        assert not accessible(c,[*boxes,[[x+u,c.b+y,z+v],[x+u+.2,c.b+y+.2,z+v+.2]]])
