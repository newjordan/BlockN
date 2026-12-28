from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document
from core.architecture.stonepagoda import PRODUCT, STACKS, VARIANTS


def build(stack, finish, size, seed=41):
    w, h, d = size
    return author_document(BuildRequest(product=PRODUCT, variant=finish, seed=seed,
                                        width=w, height=h, depth=d, parameters={'stack': stack}))


@pytest.mark.parametrize('stack,finish', list(product(STACKS, VARIANTS)))
def test_independent_stack_and_finish(stack, finish):
    size = (4., 7., 4.2)
    doc = build(stack, finish, size)
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert {p.parameters['tier'] for p in doc.placements if p.role == 'roof'} == set(range(3 if stack == STACKS[0] else 5))
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']


def test_scaling_adds_stone_units():
    small, large = [build(STACKS[1], VARIANTS[0], size) for size in ((2.6, 4., 2.6), (6., 11., 6.))]
    for role in ('footing', 'body', 'roof'):
        assert sum(p.role == role for p in large.placements) > sum(p.role == role for p in small.placements)
    assert all(c.status == 'pass' for d in (small, large) for c in historic_checks(d))


def test_seeded_roll():
    req = roll_request(PRODUCT, 41)
    assert req == roll_request(PRODUCT, 41)
    assert author_document(req).placements == author_document(req).placements
    assert build(STACKS[0], VARIANTS[0], (4., 7., 4.), 17).placements != build(STACKS[0], VARIANTS[0], (4., 7., 4.)).placements
