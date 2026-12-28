import numpy as np
import pytest
from core.architecture.cathedral import ARCHITECT, BuildDocument, BuildRequest, Cathedral, VARIANTS
from core.architecture.compiler import compile_document
from core.architecture.stone_lace import levels, pierced


@pytest.mark.parametrize('variant', VARIANTS)
def test_openwork(variant):
    c = Cathedral(BuildRequest(product='gothic-cathedral', variant=variant, detail='concept', parameters={'openwork':True}))
    for x in (-.253*c.w,.253*c.w):
        c.tower(x,c.front+.097*c.w)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    base, _, beds = levels(c)
    assert pierced(c,boxes)
    obstruction = np.array([.253*c.w,base+.52*beds[1],c.front+.097*c.w])
    assert not pierced(c,[*boxes,[obstruction-.1,obstruction+.1]])
    ribs = {}
    for p,b in zip(c.placements,blocks):
        data = b.parameters
        if data.get('register') != 'needle':
            continue
        assert b.mesh.is_volume
        if p.role == 'spire':
            ribs.setdefault((data['tower'],data['facet']),[]).append(b.mesh)
    assert len(ribs)==16
    def continuous(chain):
        return all((np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2).min(1)<1e-5).sum()==8
                   for a,b in zip(chain,chain[1:]))
    for chain in ribs.values():
        assert continuous(chain) and not continuous(chain[:2]+chain[3:])
        assert np.allclose([chain[0].bounds[0,1],chain[-1].bounds[1,1]], [base,base+beds[-1]])
