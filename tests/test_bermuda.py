from dataclasses import replace
from itertools import product

import pytest

from core.architecture.bermuda import DOOR, ENDS, HEAD, PRODUCT, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


@pytest.mark.parametrize('end,finish', list(product(ENDS, VARIANTS)))
def test_roof_and_finish(end, finish):
    doc = author_document(BuildRequest(product=PRODUCT, seed=41, variant=finish,
                                       parameters={'roof-ends': end}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((7.4, 5.6, 12.))
    assert not [c for c in historic_checks(doc) if c.status != 'pass']
    hip = [p for p in doc.placements if p.role == 'step_stone' and p.parameters['face'] == 'hip']
    assert bool(hip) == (end == 'hipped')
    if hip:
        outer = {j: max(p.position[2]+p.dimensions[2]/2 for p in hip if p.parameters['course'] == j)
                 for j in {p.parameters['course'] for p in hip}}
        assert all(outer[j] > outer[j+1] for j in range(len(outer)-1))


@pytest.mark.parametrize('end', ENDS)
def test_bounds_and_fixed_door(end):
    req = roll_request(PRODUCT, 83)
    assert req == roll_request(PRODUCT, 83)
    counts = []
    for w, h, d in ((6., 4.8, 9.), (10., 7., 18.)):
        doc = author_document(replace(req, width=w, height=h, depth=d, parameters={'roof-ends': end}))
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx((w, h, d))
        front = [p for p in doc.placements if p.role == 'wall' and p.position[2] < -d/2+.45]
        edges = [(abs(p.position[0])-p.dimensions[0]/2, p.position[1]-p.dimensions[1]/2) for p in front]
        assert min(x for x, y in edges if y < .20+HEAD-1e-8) == pytest.approx(DOOR/2)
        assert min(y for x, y in edges if x < DOOR/2-1e-8) == pytest.approx(.20+HEAD)
        counts.append((sum(p.role == 'glass' for p in doc.placements),
                       sum(p.role == 'step_stone' for p in doc.placements)))
        assert not [c for c in historic_checks(doc) if c.status != 'pass']
    assert all(small < big for small, big in zip(*counts))
