"""Walk each chain of rear bed edges from the sill through the crown and back."""
import numpy as np
import pytest

from core.architecture import BuildDocument, BuildRequest
from core.architecture.cathedral import ARCHITECT, Cathedral
from core.architecture.compiler import compile_document
from core.architecture.masonry import MAX_COURSE, MAX_STRETCHER


def seated(blocks):
    for order in range(3):
        stones = [b for b in blocks if b.parameters.get('order') == order]
        legs = [[b for b in stones if b.parameters.get('side') == side] for side in (-1, 1)]
        head = [b for b in stones if 'stone' in b.parameters]
        if sum(b.parameters['unit'] == 'keystone' for b in head) != 1:
            return False
        if not all(leg and abs(leg[0].mesh.bounds[0, 1] - .45) < 1e-5 for leg in legs):
            return False
        chain = legs[0] + head + legs[1][::-1]
        for a, b in zip(chain, chain[1:]):
            delta = a.mesh.vertices[:, None, :] - b.mesh.vertices[None, :, :]
            if (np.linalg.norm(delta, axis=2).min(axis=1) < 1e-5).sum() < 2:
                return False
    return True


@pytest.mark.parametrize('detail', ['concept', 'standard', 'presentation'])
def test_bedded_orders(detail):
    c = Cathedral(BuildRequest(product='gothic-cathedral', seed=41, detail=detail))
    c.portal(0, c.front-c.t, c.n*1.23, c.h*.182, wall_face=-c.t*.5)
    result = compile_document(BuildDocument(ARCHITECT, c.request, c.placements))
    blocks = [b for b in result.scene.blocks if b.parameters.get('construction') == 'ordered archivolt']
    assert seated(blocks)
    for b in blocks:
        assert b.mesh.is_volume
        assert b.mesh.extents[1] <= MAX_COURSE
        assert max(b.mesh.extents) <= MAX_STRETCHER
    for unit in ('keystone', 'voussoir', 'jamb', 'impost', 'base'):
        victim = next(b for b in blocks if b.parameters['unit'] == unit)
        assert not seated([b for b in blocks if b is not victim])


def test_nave_damage():
    from scripts.cathedral_plates import clear_nave
    floor = [[-2, 0, -30], [2, .45, 0]]
    assert clear_nave([floor])
    assert not clear_nave([floor, [[-.1, .45, -27], [.1, 2, -26]]])
    assert not clear_nave([])
