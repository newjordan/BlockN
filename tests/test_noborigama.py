from dataclasses import replace
from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.noborigama import GRADES, PRODUCT, VARIANTS
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def make(climb, finish, size=(4, 5, 12), seed=41):
    doc = author_document(BuildRequest(product=PRODUCT, variant=finish, seed=seed,
                                       width=size[0], height=size[1], depth=size[2],
                                       parameters={'climb': climb}))
    low, high = extent(doc.placements)
    assert high-low == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc


def springs(doc):
    return sorted({round(p.position[1]-p.dimensions[1]/2, 6) for p in doc.placements
                   if p.role == 'vault' and p.parameters['wedge'] == 0})


@pytest.mark.parametrize('climb,finish', list(product(GRADES, VARIANTS)))
def test_styles_mix_with_finishes(climb, finish):
    doc = make(climb, finish)
    levels = springs(doc)
    assert len(levels) == 4
    step = levels[1]-levels[0]
    target = .25 if climb == GRADES[0] else .36
    assert target*.91 <= step <= target*1.09
    assert levels[-1]-levels[0] == pytest.approx(3*step, abs=4e-6)


def test_depth_adds_whole_chambers_and_seed_changes_step():
    small = make(GRADES[1], VARIANTS[0], (3, 6, 8))
    large = make(GRADES[1], VARIANTS[0], (5, 4.6, 18))
    changed = make(GRADES[1], VARIANTS[0], (3, 6, 8), seed=42)
    assert len(springs(large)) > len(springs(small))
    assert springs(changed) != springs(small)
    assert roll_request(PRODUCT, 42) == roll_request(PRODUCT, 42)
    for doc in (small, large):
        side = [p for p in doc.placements if p.role == 'lintel' and p.position[0] > 1]
        assert len(side) == len(springs(doc))-1
        assert [p.dimensions[2] for p in side] == pytest.approx([1.06]*len(side))


def test_blocked_fire_passage_is_detected():
    doc = make(GRADES[0], VARIANTS[0])
    lintel = next(p for p in doc.placements if p.role == 'lintel' and p.parameters['chamber'] == 1
                  and p.position[0] == 0)
    x, y, z = lintel.position
    doc.placements.append(replace(lintel, position=(x, y-.62, z)))
    check = next(c for c in historic_checks(doc) if c.code == 'noborigama.flame_passages')
    assert check.status == 'fail'
