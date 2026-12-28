from itertools import product
from math import atan2, pi

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.pigeontower import BASE, CROWNS, DOOR, HEAD, PRODUCT, VARIANTS
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def tower(crown=CROWNS[0], finish=VARIANTS[0], seed=41, **size):
    return author_document(BuildRequest(product=PRODUCT, seed=seed, variant=finish,
                                        parameters={'crown': crown}, **size))


@pytest.mark.parametrize('crown,finish', list(product(CROWNS, VARIANTS)))
def test_nesting_tower(crown, finish):
    doc = tower(crown, finish)
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((6, 8, 6))
    assert all(check.status == 'pass' for check in historic_checks(doc))
    roles = {role: [p for p in doc.placements if p.role == role]
             for role in ('nest_shelf', 'nest_web', 'flight_pier', 'lintel', 'shell')}
    assert len({p.parameters['row'] for p in roles['flight_pier']}) == CROWNS.index(crown)+1
    assert roles['shell'][0].material[0] == (167 if finish == VARIANTS[0] else 199)
    assert roles['lintel'][0].position[1]-roles['lintel'][0].dimensions[1]/2 == pytest.approx(BASE+HEAD)
    # No front-facing member below the lintel cuts into the half-width of the opening.
    for role in ('nest_shelf', 'nest_web', 'shell'):
        for p in roles[role]:
            if p.position[1]-p.dimensions[1]/2 >= BASE+HEAD-1e-8:
                continue
            for x, _, z in p.parameters['vertices']:
                x = x*p.dimensions[0]+p.position[0]
                z = z*p.dimensions[2]+p.position[2]
                if abs(atan2(x, -z)) < pi/6:
                    assert abs(x) >= DOOR/2-1e-8


def test_size_scaling_and_repeatable_seed():
    small = tower(width=5, height=6, depth=5)
    large = tower(width=8, height=11, depth=8)
    for doc, size in ((small, (5, 6, 5)), (large, (8, 11, 8))):
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size)
        assert all(check.status == 'pass' for check in historic_checks(doc))
    for role in ('shell', 'nest_shelf', 'flight_pier'):
        assert sum(p.role == role for p in large.placements) > sum(p.role == role for p in small.placements)
    assert roll_request(PRODUCT, 77) == roll_request(PRODUCT, 77)
    first, again, different = (tower(seed=s) for s in (77, 77, 78))
    assert first.placements == again.placements
    assert first.placements != different.placements
