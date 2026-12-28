from itertools import product

import pytest

from core.architecture.baltimorerow import CORNICES, DOOR, LANDING, PRODUCT, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def make(style, finish, size):
    doc = author_document(BuildRequest(product=PRODUCT, variant=finish, seed=41,
                                       width=size[0], height=size[1], depth=size[2],
                                       parameters={'cornice': style}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc


@pytest.mark.parametrize('style,finish', list(product(CORNICES, VARIANTS)))
def test_cornice_and_finish_are_independent(style, finish):
    doc = make(style, finish, (7.2, 6.7, 7))
    cornice = [p for p in doc.placements if p.role == 'cornice']
    assert {p.substance for p in cornice} == {
        'softwood' if style == CORNICES[0] else 'fired-clay-brick'}
    assert min(p.position[2]-p.dimensions[2]/2 for p in cornice) == pytest.approx(
        -3.5+1.28-(.19 if style == CORNICES[0] else .14))
    assert len({p.material for p in doc.placements if p.role == 'brick'}) >= 5


def test_growth_adds_lots_and_stories_instead_of_stretching_doors():
    doc = make(CORNICES[1], VARIANTS[0], (19.8, 10.3, 12))
    stoops = [p for p in doc.placements if p.role == 'stoop']
    assert len(stoops) == 15
    assert {p.substance for p in stoops} == {'marble'}
    assert max(p.position[1]+p.dimensions[1]/2 for p in stoops) == pytest.approx(LANDING)
    doors = [p for p in doc.placements if p.role == 'lintel' and p.dimensions[0] > 1.0]
    assert [p.dimensions[0] for p in doors] == pytest.approx([DOOR+.14]*5)
    assert len({p.parameters['party'] for p in doc.placements if 'party' in p.parameters}) == 6
    assert sum(p.role == 'glass' for p in doc.placements) == 5*(8+6)
    assert roll_request(PRODUCT, 41) == roll_request(PRODUCT, 41)
