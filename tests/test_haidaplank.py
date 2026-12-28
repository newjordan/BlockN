from collections import Counter
from itertools import product

import pytest

from core.architecture.haidaplank import DOOR, FLOOR, FRONTS, HEAD, PRODUCT, VARIANTS, PlankHouse, rule_checks
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(front, finish, size=(12., 5.8, 14.)):
    w, h, d = size
    return author_document(BuildRequest(product=PRODUCT, seed=41, variant=finish,
                                        width=w, height=h, depth=d, parameters={'front-eave': front}))


@pytest.mark.parametrize('front,finish', list(product(FRONTS, VARIANTS)))
def test_independent_front_eave_and_finish(front, finish):
    doc = build(front, finish)
    lintel = next(p for p in doc.placements if p.role == 'lintel')
    assert lintel.position[2] + 7 == pytest.approx((.72 if front == FRONTS[0] else 1.78)+.07)
    assert {p.substance for p in doc.placements if p.role == 'floor'} == {
        'basalt' if finish == VARIANTS[0] else 'granite'}
    assert not [c for c in historic_checks(doc) if c.status != 'pass']


def test_growth_keeps_fixed_entrance():
    counts = []
    for size in ((8., 4.6, 9.), (16., 8., 22.)):
        doc = build(FRONTS[1], VARIANTS[1], size)
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size, abs=2e-6)
        _, front, _ = PlankHouse(doc.request).layout()
        panels = [p for p in doc.placements if p.role in ('wall', 'lintel')]

        def occupied(x, y):
            return any(all(abs(v-c) < d/2-1e-6 for v,c,d in zip((x,y,front+.06), p.position,p.dimensions))
                       for p in panels)

        assert not any(occupied(x, FLOOR+HEAD-.01) for x in (-DOOR/2+.01, 0., DOOR/2-.01))
        assert all(occupied(x, FLOOR+HEAD-.01) for x in (-DOOR/2-.02, DOOR/2+.02))
        assert occupied(0., FLOOR+HEAD+.01)
        assert not [c for c in historic_checks(doc) if c.status != 'pass']
        counts.append(Counter(p.role for p in doc.placements))
    assert all(counts[1][r] > counts[0][r] for r in ('wall', 'tie', 'gable', 'rafter', 'roof'))


def test_reproducible_roll_and_incomplete_frame():
    request = roll_request(PRODUCT, 41)
    assert request == roll_request(PRODUCT, 41)
    doc = author_document(request)
    assert doc.placements == author_document(request).placements
    doc.placements.remove(next(p for p in doc.placements if p.role == 'post'))
    assert not next(c for c in rule_checks(doc, None) if c[0] == 'gable_frames')[1]
