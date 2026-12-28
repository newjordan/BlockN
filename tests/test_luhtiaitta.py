from dataclasses import replace
from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.luhtiaitta import PRODUCT, STAIRS, VARIANTS
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(size, stair, variant, seed=41):
    doc = author_document(BuildRequest(product=PRODUCT, width=size[0], height=size[1],
                                       depth=size[2], variant=variant, seed=seed,
                                       parameters={'stair': stair}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc


@pytest.mark.parametrize('stair,variant', list(product(STAIRS, VARIANTS)))
def test_stair_mirrors_independently_of_finish(stair, variant):
    parts = build((11, 6.6, 7), stair, variant).placements
    landing, = [p for p in parts if p.parameters.get('landing')]
    assert (landing.position[0] < 0) == (stair == STAIRS[0])
    assert max(p.dimensions[0] for p in parts if p.role == 'roof') == pytest.approx(
        .66 if variant == VARIANTS[1] else .30, abs=.025)
    treads = sorted((p for p in parts if p.role == 'tread'), key=lambda p: p.position[1])
    assert (treads[-1].position[0] < treads[0].position[0]) == (stair == STAIRS[0])


def test_scaling_adds_compartments_and_seed_changes_height():
    small = build((8, 6, 6), STAIRS[0], VARIANTS[0])
    large = build((18, 8, 9), STAIRS[1], VARIANTS[1])
    for doc, bays in ((small, 3), (large, 6)):
        entries = {(p.parameters['bay'], p.parameters['tier']) for p in doc.placements if p.role == 'door'}
        assert entries == set(product(range(bays), range(2)))
    rolled = roll_request(PRODUCT, 7)
    assert rolled == roll_request(PRODUCT, 7)
    rerolled = build((8, 6, 6), STAIRS[0], VARIANTS[0], seed=rolled.seed)
    assert max(p.position[1] for p in rerolled.placements if p.role == 'tread') != max(
        p.position[1] for p in small.placements if p.role == 'tread')


def test_guard_in_landing_is_detected():
    doc = build((8, 6, 6), STAIRS[0], VARIANTS[0])
    guard = next(p for p in doc.placements if p.parameters.get('guard'))
    doc.placements[doc.placements.index(guard)] = replace(guard, position=(-3.1, *guard.position[1:]))
    assert next(c for c in historic_checks(doc)
                if c.code == 'luhtiaitta.landing_access').status == 'fail'
