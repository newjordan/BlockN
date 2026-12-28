import numpy as np
import pytest
from core.architecture.cathedral import ARCHITECT, BuildDocument, BuildRequest, Cathedral
from core.architecture.compiler import compile_document
from scripts.crossing_plates import bearings, clear


@pytest.fixture(scope='module')
def crossing():
    c = Cathedral(BuildRequest(product='gothic-cathedral',parameters={'crossing_frame':True}))
    c.transept()
    parts = [p for p in c.placements if p.parameters.get('register') in
             ('cross_drum','quoin','foot','impost','cross_order','curb')]
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,parts)).scene.blocks
    assert all(b.mesh.is_volume for b in blocks)
    return c,blocks


@pytest.mark.parametrize('unit',['foot','cross_drum','impost','quoin','curb'])
def test_corner_bearings(crossing,unit):
    c,blocks = crossing
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert bearings(boxes,c)
    candidates = [i for i,b in enumerate(blocks) if b.parameters['register']==unit]
    # Longest curb stretcher in the first course includes the corner lap.
    for i in candidates:
        if not bearings(np.delete(boxes,i,0),c):
            boxes[i,:,1] += .2
            assert not bearings(boxes,c)
            break
    else:
        pytest.fail('no load-bearing '+unit)


def test_cross_orders(crossing):
    c,blocks = crossing
    def joined(order):
        for a,b in zip(order,order[1:]):
            gaps = np.linalg.norm(a[:,None]-b,axis=2)
            if (gaps.min(axis=1)<1e-5).sum()!=4:
                return False
        return True
    for face in range(4):
        order = [b.mesh.vertices.copy() for b in blocks if b.parameters.get('face')==face
                 and b.parameters['unit']!='spandrel']
        k = len(order)//2
        assert joined(order) and not joined(order[:k]+order[k+1:])
        order[k] += [0,.2,0]
        assert not joined(order)


def test_cross_passages():
    c = Cathedral(BuildRequest(product='gothic-cathedral',parameters={'crossing_frame':True}))
    c.foundation()
    c.transept()
    boxes = np.array([(p.position-np.array(p.dimensions)/2,p.position+np.array(p.dimensions)/2)
                      for p in c.placements if p.position[1]<3])
    assert clear(boxes,c.cross)
    for x,z in ((0,c.cross+4),(5,c.cross)):
        assert not clear(np.vstack((boxes,[[[x,c.b,z],[x+1,3,z+1]]])),c.cross)
