from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.pressoir import MILL_RADIUS, PRODUCT, SCREENS, VARIANTS
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(style, finish, size):
    return author_document(BuildRequest(product=PRODUCT, variant=finish, seed=41,
                                        width=size[0], height=size[1], depth=size[2],
                                        parameters={'sides': style}))


@pytest.mark.parametrize('style,finish', list(product(SCREENS, VARIANTS)))
def test_independent_styles_and_materials(style, finish):
    doc = build(style, finish, (8., 6., 14.))
    screens = [p for p in doc.placements if p.role == 'screen']
    assert bool(screens) == (style == SCREENS[1])
    assert all(p.position[0] > 0 and p.parameters['bay'] > 0 for p in screens)
    assert next(p for p in doc.placements if p.role == 'roof').substance == (
        'slate' if finish == VARIANTS[1] else 'terracotta')
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']


def test_growth_and_equipment_scale():
    counts = []
    for size in [(7., 5., 12.), (11., 5., 24.), (11., 8., 24.)]:
        doc = build(SCREENS[1], VARIANTS[1], size)
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size)
        lo, hi = extent([p for p in doc.placements if p.role == 'trough'])
        assert (hi-lo)[[0, 2]] == pytest.approx([2*MILL_RADIUS]*2)
        counts.append(sum(p.role == 'tie' for p in doc.placements))
        assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    assert counts[0] < counts[1] == counts[2]


def test_seeded_roll():
    request = roll_request(PRODUCT, 41)
    assert request == roll_request(PRODUCT, 41)
    assert author_document(request).placements == author_document(request).placements
