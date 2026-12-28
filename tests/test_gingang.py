from collections import Counter
from itertools import product

import pytest

from core.architecture.gingang import ENTRY, PLANS, PRODUCT, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(plan, finish, size):
    return author_document(BuildRequest(product=PRODUCT, seed=41, variant=finish,
                                        width=size[0], height=size[1], depth=size[2],
                                        parameters={'wall-plan': plan}))


@pytest.mark.parametrize('plan,finish', list(product(PLANS, VARIANTS)))
def test_plans_and_finishes(plan, finish):
    doc = build(plan, finish, (9., 5.8, 9.))
    n = 8 if plan == PLANS[0] else 12
    counts = Counter(p.role for p in doc.placements)
    assert counts['hip'] == n
    assert counts['purlin'] == 3*n
    assert next(p for p in doc.placements if p.role == 'jamb').material[:3] == (
        (169,151,114) if finish == VARIANTS[0] else (155,102,82))
    assert not [c for c in historic_checks(doc) if c.status != 'pass']


@pytest.mark.parametrize('plan', PLANS)
def test_growing_roof_preserves_door(plan):
    small = build(plan, VARIANTS[0], (8., 5., 8.3))
    size = (13., 8., 12.)
    big = build(plan, VARIANTS[0], size)
    assert sum(p.role == 'slate' for p in big.placements) > sum(p.role == 'slate' for p in small.placements)
    for doc in (small, big):
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx((doc.request.width,doc.request.height,doc.request.depth))
        for p in doc.placements:
            if (p.role == 'jamb' or p.role == 'wall' and p.parameters['face'] == 0):
                x,y,_ = p.position
                w,h,_ = p.dimensions
                assert abs(x)-w/2 >= ENTRY[0]/2-1e-7 or y-h/2 >= .14+ENTRY[1]-1e-7 or y+h/2 <= .14+1e-7
        assert not [c for c in historic_checks(doc) if c.status != 'pass']


def test_seeded_roll_and_missing_hip():
    req = roll_request(PRODUCT, 41)
    assert req == roll_request(PRODUCT, 41)
    doc = author_document(req)
    assert doc.placements == author_document(req).placements
    doc.placements.remove(next(p for p in doc.placements if p.role == 'hip'))
    assert next(c for c in historic_checks(doc) if c.code == 'gingang.roof_hips').status == 'fail'
