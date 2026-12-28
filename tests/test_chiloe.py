from itertools import product

import pytest

from core.architecture.chiloe import DOOR, HEAD, PRODUCT, SPIRES, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


@pytest.mark.parametrize('spire,finish', list(product(SPIRES, VARIANTS)))
def test_spire_and_finish_are_independent(spire, finish):
    doc = author_document(BuildRequest(product=PRODUCT, seed=41, variant=finish,
                                       parameters={'spire-profile': spire}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((10, 16, 22))
    assert not [c for c in historic_checks(doc) if c.status != 'pass']
    assert {p.parameters['segment'] for p in doc.placements if p.role == 'spire'} == (
        {0, 1} if spire == SPIRES[1] else {0})


def test_scaling_adds_bays_without_stretching_door():
    glazing = []
    for w, h, d in ((13, 14, 17), (13, 21, 32)):
        doc = author_document(BuildRequest(product=PRODUCT, seed=72, width=w, height=h, depth=d))
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx((w, h, d))
        portal = [(abs(p.position[0])-p.dimensions[0]/2, p.position[1]-p.dimensions[1]/2)
                  for p in doc.placements if p.role == 'board' and abs(p.position[2]+d/2-2.42) < .09]
        assert min(x for x, y in portal if y < .22+HEAD-1e-8) == pytest.approx(DOOR/2)
        assert min(y for x, y in portal if x < DOOR/2-1e-8) == pytest.approx(.22+HEAD)
        glazing.append(sum(p.role == 'glazing' for p in doc.placements))
        assert not [c for c in historic_checks(doc) if c.status != 'pass']
    assert glazing[1] > glazing[0]
    assert roll_request(PRODUCT, 72) == roll_request(PRODUCT, 72)
