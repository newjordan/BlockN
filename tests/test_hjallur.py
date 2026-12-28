from dataclasses import replace
from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.hjallur import DOOR, HEAD, PRODUCT, SCREENS, VARIANTS
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(screen, finish, size=(3.8, 3.6, 6.)):
    return author_document(BuildRequest(product=PRODUCT, seed=41, variant=finish,
                                        width=size[0], height=size[1], depth=size[2],
                                        parameters={'screen': screen}))


@pytest.mark.parametrize('screen,finish', list(product(SCREENS, VARIANTS)))
def test_screen_spacing_and_independent_finishes(screen, finish):
    doc = build(screen, finish)
    side = sorted((p for p in doc.placements if p.role == 'batten' and
                   p.parameters.get('face') == 'side' and p.position[0] > 0),
                  key=lambda p: p.position[2])
    gaps = [b.position[2]-a.position[2]-(a.dimensions[2]+b.dimensions[2])/2
            for a, b in zip(side, side[1:])]
    assert min(gaps) == pytest.approx(.055 if screen == SCREENS[0] else .025)
    assert not [c for c in historic_checks(doc) if c.status != 'pass']
    slat = next(p for p in doc.placements if p.parameters.get('face') == 'front'
                and p.role == 'batten')
    doc.placements.append(replace(slat, id='obstruction', position=(0., *slat.position[1:])))
    assert next(c for c in historic_checks(doc) if c.code.endswith('clear_drying_room_entry')).status == 'fail'


def test_envelope_and_frame_growth():
    counts = []
    for size in ((2.8, 3.3, 4.), (5., 3.3, 10.), (5., 4.4, 10.)):
        doc = build(SCREENS[0], VARIANTS[0], size)
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size)
        jambs = [p for p in doc.placements if p.role == 'post' and p.parameters.get('face') == 'front']
        assert len(jambs) == 2
        for p in jambs:
            assert abs(p.position[0])-p.dimensions[0]/2 == pytest.approx(DOOR/2)
            assert p.dimensions[1] == pytest.approx(HEAD)
        counts.append(sum(p.role == 'pier' for p in doc.placements))
        assert not [c for c in historic_checks(doc) if c.status != 'pass']
    assert counts[0] < counts[1] == counts[2]


def test_seeded_roll():
    req = roll_request(PRODUCT, 41)
    assert req == roll_request(PRODUCT, 41)
    assert author_document(req).placements == author_document(req).placements
