from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from core.architecture.charcoalkiln import BASE, DOOR, DRAFT, PRODUCT, VARIANTS, VENT_LOW, VENT_HIGH
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(draft, finish, size):
    return author_document(BuildRequest(product=PRODUCT, seed=41, variant=finish,
                                        width=size[0], height=size[1], depth=size[2],
                                        parameters={'draft': draft}))


@pytest.mark.parametrize('draft,finish', list(product(DRAFT, VARIANTS)))
def test_intakes_and_finishes(draft, finish):
    doc = build(draft, finish, (8., 6., 8.))
    assert {p.substance for p in doc.placements} == {
        'sandstone' if finish == VARIANTS[0] else 'limestone'}
    assert not [c for c in historic_checks(doc) if c.status != 'pass']
    # Rotate an actual stone into the port at the back (common to both rhythms).
    stone = next(p for p in doc.placements if p.role == 'shell' and
                 VENT_LOW < p.position[1] < VENT_HIGH)
    doc.placements.append(replace(stone, id='blocked-port', position=(0., stone.position[1], 3.76)))
    assert next(c for c in historic_checks(doc) if c.code == 'charcoalkiln.draft_clearance').status == 'fail'


def test_scale_and_loading_mouth():
    counts = []
    for size in ((6., 4.5, 6.2), (10., 7.5, 9.6)):
        doc = build(DRAFT[1], VARIANTS[0], size)
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size)
        shell = [p for p in doc.placements if p.role == 'shell']
        counts.append(len(shell))
        jamb = [p for p in doc.placements if p.role == 'door_dressing'
                and p.position[1]-p.dimensions[1]/2 == pytest.approx(BASE)]
        assert jamb
        for p in jamb:
            points = np.asarray(p.parameters['vertices'])*p.dimensions+p.position
            assert np.min(abs(points[:, 0])) == pytest.approx(DOOR/2)
        assert not [c for c in historic_checks(doc) if c.status != 'pass']
    assert counts[1] > counts[0]


def test_seeded_roll():
    req = roll_request(PRODUCT, 41)
    assert req == roll_request(PRODUCT, 41)
    assert author_document(req).placements == author_document(req).placements
