from collections import Counter
from itertools import product

import pytest

from core.architecture.gasholder import LIFTS, PRODUCT, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(lift, finish, size):
    return author_document(BuildRequest(product=PRODUCT, variant=finish, seed=41,
                                        width=size[0], height=size[1], depth=size[2],
                                        parameters={'lift': lift}))


@pytest.mark.parametrize('lift,finish', list(product(LIFTS, VARIANTS)))
def test_lift_and_finish_are_independent(lift, finish):
    doc = build(lift, finish, (18., 12., 17.))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((18., 12., 17.))
    shoes = [p for p in doc.placements if p.role == 'shoe']
    assert {round(p.position[1], 6) for p in shoes} == {9.41 if lift == LIFTS[1] else 5.45}
    assert len({p.parameters['bay'] for p in shoes}) == len(shoes)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']


def test_growth_adds_bays_and_panels():
    counts = []
    for size in ((12., 8., 12.), (28., 16., 28.)):
        doc = build(LIFTS[1], VARIANTS[0], size)
        counts.append(Counter(p.role for p in doc.placements))
        lo, hi = extent([p for p in doc.placements if p.role == 'plinth'])
        assert (hi-lo)[[0, 2]] == pytest.approx((size[0], size[2]))
        assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    assert all(counts[1][role] > counts[0][role] for role in ('rail', 'plate', 'tie', 'cap'))


def test_seeded_roll_is_reproducible():
    request = roll_request(PRODUCT, 41)
    assert request == roll_request(PRODUCT, 41)
    assert author_document(request).placements == author_document(request).placements
