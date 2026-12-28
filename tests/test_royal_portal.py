import numpy as np
import pytest
from core.architecture.cathedral import ARCHITECT, BuildDocument, BuildRequest, Cathedral, VARIANTS
from core.architecture.compiler import compile_document
from core.architecture.royal_portal import clear_doors


@pytest.mark.parametrize('variant',VARIANTS)
def test_royal(variant):
    c = Cathedral(BuildRequest(product='gothic-cathedral', variant=variant, detail='concept', parameters={'royal_portal':True}))
    c.west()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = [b.mesh.bounds for b in blocks]
    assert clear_doors(c,boxes)
    def group(tag):
        return [b for b in blocks if b.parameters.get('register')==tag]
    assert len(group('crown'))==10
    pier = group('trumeau')
    def seated(chain):
        return all(abs(a.mesh.bounds[1,1]-b.mesh.bounds[0,1])<1e-5 for a,b in zip(chain,chain[1:]))
    assert seated(pier) and not seated(pier[:1]+pier[2:])
    for side in (-1,1):
        p = np.array([side*.3*c.n,c.b+1,c.front])
        assert not clear_doors(c,[*boxes,[p-.1,p+.1]])
        chain = [b.mesh for b in group('jack') if b.parameters['side']==side]
        def keyed(stones):
            return all((np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2).min(1)<1e-5).sum()>=2
                       for a,b in zip(stones,stones[1:]))
        assert len(chain)==7 and all(m.is_volume for m in chain)
        assert keyed(chain) and not keyed(chain[:3]+chain[4:])
