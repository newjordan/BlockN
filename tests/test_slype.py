import numpy as np
import pytest
from core.architecture.cathedral import ARCHITECT, BuildDocument, BuildRequest, Cathedral
from core.architecture.compiler import compile_document
from scripts.slype_plates import Z, clear, supported


@pytest.fixture(scope='module')
def passage():
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'cloister':True}))
    c.foundation()
    c.longitudinal()
    parts = [p for p in c.placements if 6<p.position[0]<18 and abs(p.position[2]-Z)<4 and p.position[1]<8]
    return compile_document(BuildDocument(ARCHITECT,c.request,parts)).scene.blocks


@pytest.mark.parametrize('part',['cheek','springer','voussoir'])
def test_sleeper_chain(passage,part):
    boxes = np.array([b.mesh.bounds for b in passage])
    assert supported(boxes)
    i = next(i for i,b in enumerate(passage) if b.parameters.get('register')=='slype'
             and b.parameters.get('part',b.parameters.get('unit'))==part)
    assert not supported(np.delete(boxes,i,axis=0))
    boxes[i,:,1] += .14
    assert not supported(boxes)


def test_keys(passage):
    def closed(ring):
        return all((np.linalg.norm(a[:,None]-b,axis=2).min(1)<1e-5).sum()==4
                   for a,b in zip(ring,ring[1:]))

    for n in range(6):
        blocks = [b for b in passage if b.parameters.get('register')=='slype' and b.parameters.get('ring')==n]
        assert len(blocks)==9 and all(b.mesh.is_volume for b in blocks)
        ring = [b.mesh.vertices.copy() for b in blocks]
        assert closed(ring) and not closed(ring[:4]+ring[5:])
        ring[4] += [0,.2,0]
        assert not closed(ring)


def test_aisle(passage):
    boxes = np.array([b.mesh.bounds for b in passage])
    assert clear(boxes)
    assert not clear(np.vstack((boxes,[[[12,.45,Z-.7],[13,2,Z+.7]]])))
    assert not clear(boxes[boxes[:,1,1]>.46])
