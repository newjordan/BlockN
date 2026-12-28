from collections import Counter
from itertools import product
from math import ceil

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.saltpan import ENTRY_HEIGHT, ENTRY_WIDTH, MONITORS, PRODUCT, VARIANTS
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(monitor, variant, size=(10., 7., 21.)):
    w, h, d = size
    return author_document(BuildRequest(product=PRODUCT, seed=41, variant=variant,
                                        width=w, height=h, depth=d,
                                        parameters={'steam-monitor': monitor}))


@pytest.mark.parametrize('monitor,variant', list(product(MONITORS, VARIANTS)))
def test_monitor_and_finish(monitor, variant):
    doc = build(monitor, variant)
    slats = [p for p in doc.placements if p.role == 'louver']
    assert len(slats) == (48 if monitor == MONITORS[1] else 0)
    for side in (-1, 1):
        rows = sorted((p for p in slats if p.parameters['side'] == side and p.parameters['bay'] == 0),
                      key=lambda p: p.position[1])
        assert all(b.position[1]-a.position[1] > (a.dimensions[1]+b.dimensions[1])/2
                   for a, b in zip(rows, rows[1:]))
    assert next(p for p in doc.placements if p.role == 'tie').material[:3] == (
        (91, 65, 48) if variant == VARIANTS[0] else (47, 45, 41))
    assert not [c for c in historic_checks(doc) if c.status != 'pass']


@pytest.mark.parametrize('size', [(8., 6., 14.), (15., 10., 36.)])
def test_envelope_and_growth(size):
    doc = build(MONITORS[1], VARIANTS[0], size)
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    count = Counter(p.role for p in doc.placements)
    bays = ceil(size[2]/3.5)
    assert count['rafter'] == 4*(bays+1)
    assert count['louver'] == 8*bays
    assert not [c for c in historic_checks(doc) if c.status != 'pass']
    for p in doc.placements:
        if p.role == 'wall' and p.parameters.get('face') == 'front':
            x, y, _ = p.position
            w, h, _ = p.dimensions
            assert abs(x)-w/2 >= ENTRY_WIDTH/2-1e-6 or y-h/2 >= .18+ENTRY_HEIGHT-1e-6


def test_repeatable_roll_and_missing_slat():
    req = roll_request(PRODUCT, 41)
    assert req == roll_request(PRODUCT, 41)
    assert author_document(req).placements == author_document(req).placements
    doc = build(MONITORS[1], VARIANTS[1])
    doc.placements.remove(next(p for p in doc.placements if p.role == 'louver'))
    assert next(c for c in historic_checks(doc) if c.code == 'saltpan.steam_monitor').status == 'fail'
