from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.bryggen import Bryggen, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_warehouse_envelope_and_loading_stack(profile, variant, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, variant=variant,
                       parameters={'loading-doors': profile}, seed=43)
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    _, _, _, stations, levels, _ = Bryggen(req).layout()
    assert max(b-a for a,b in zip(stations, stations[1:])) <= 2.45*1.12
    assert levels == (2 if h < 9.2 else 3)
    trims = [p for p in doc.placements if p.role == 'trim' and p.dimensions[1] > 1]
    assert len(trims) == 2*levels
    assert {round(p.dimensions[1], 5) for p in trims} == {1.94}
    assert {p.substance for p in doc.placements if p.role == 'tile'} == {
        'slate' if variant == VARIANTS[1] else 'clay-roof-tile'}
    assert [c[0] for c in rule_checks(doc, None) if not c[1]] == []


def test_seeded_growth_and_detected_damage():
    req = roll_request(PRODUCT, 19)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert len(Bryggen(replace(req, depth=20)).layout()[3]) > len(Bryggen(replace(req, depth=8)).layout()[3])
    assert len({len(Bryggen(replace(req, seed=i)).layout()[3]) for i in range(32)}) > 1
    no_hoist = replace(doc, placements=[p for p in doc.placements if p.role != 'hoist'])
    assert [c[0] for c in rule_checks(no_hoist, None) if not c[1]] == ['quay_loading_gear']
    _, _, _, stations, _, _ = Bryggen(req).layout()
    board = next(p for p in doc.placements if p.role == 'board')
    blocked = replace(doc, placements=[*doc.placements, replace(board, id='blocker',
                      position=(0, 1.4, stations[0]))])
    assert [c[0] for c in rule_checks(blocked, None) if not c[1]] == ['open_loading_stack']
