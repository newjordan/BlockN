from itertools import product

import pytest

from core.architecture.gavit import CROWNS, PRODUCT, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(crown, finish, size):
    return author_document(BuildRequest(product=PRODUCT, variant=finish, seed=41,
                                        width=size[0], height=size[1], depth=size[2],
                                        parameters={'crown': crown}))


@pytest.mark.parametrize('crown,finish', list(product(CROWNS, VARIANTS)))
def test_crown_independent_of_finish(crown, finish):
    doc = build(crown, finish, (10., 7., 9.))
    coping = [p for p in doc.placements if p.role == 'coping']
    lo, hi = extent(coping)
    assert hi[1]-lo[1] == pytest.approx(.80 if crown == CROWNS[1] else .34)
    assert {p.substance for p in coping} == {'basalt' if finish == VARIANTS[1] else 'tuff'}
    bearings = [p for p in doc.placements if p.parameters.get('crown_bearing')]
    assert len(bearings) == 4
    assert sum(p.parameters.get('keystone') is True and p.parameters.get('crossing') is True
               for p in doc.placements) == 4
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']


def test_growth_adds_masonry_without_widening_portal():
    sizes = [(8., 6., 8.), (13., 8., 13.)]
    counts = []
    for size in sizes:
        doc = build(CROWNS[1], VARIANTS[0], size)
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size)
        portal = [p for p in doc.placements if p.role == 'voussoir' and
                  p.parameters.get('opening_id') == 'west-portal']
        lo, hi = extent(portal)
        assert hi[0]-lo[0] == pytest.approx(2*(.78+.23))
        counts.append(sum(p.role == 'roof' for p in doc.placements))
        assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    assert counts[1] > counts[0]


def test_seeded_roll_is_reproducible():
    request = roll_request(PRODUCT, 41)
    assert request == roll_request(PRODUCT, 41)
    assert author_document(request).placements == author_document(request).placements
