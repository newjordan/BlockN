from dataclasses import replace
from itertools import product
from math import cos, radians, sin

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.ophaalbrug import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('pose', PROFILES)
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_drawbridge_at_size_extremes(pose, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                       parameters={'pose': pose}, variant=VARIANTS[PROFILES.index(pose)])
    doc = author_document(req)
    rules = doc.metadata['ophaalbrug_rules']
    angle = radians(rules['lift_degrees'])
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi[0::2] == pytest.approx((w/2, d/2))
    assert (hi[1] > h+1.) if pose == 'canal-open' else (hi[1] == pytest.approx(h))
    a, b = -d/2+1.42, d/2-.92
    reach = .86*(b-a)
    for side in (-1, 1):
        pins = [p.position for p in doc.placements if p.role == 'pin' and p.parameters['side'] == side]
        assert len(pins) == 4
        for index, y in enumerate((.68, h-.23)):
            x = side*(w/2-.16)
            assert pins[index] == pytest.approx((x, y, a))
            assert pins[index+2] == pytest.approx((x, y+reach*sin(angle), a+reach*cos(angle)))
    decks = [p for p in doc.placements if p.role == 'plank']
    if pose == 'road-open':
        assert all(p.position[1]+p.dimensions[1]/2 == pytest.approx(.76) for p in decks)
        assert decks[0].position[2]-decks[0].dimensions[2]/2 == pytest.approx(a+.0025)
        assert decks[-1].position[2]+decks[-1].dimensions[2]/2 == pytest.approx(b-.0025)
    else:
        assert decks[-1].position[2]+decks[-1].dimensions[2]/2 < b-1.
    assert all(c[1] for c in rule_checks(doc, None))


def test_growth_reroll_and_missing_link():
    req = roll_request(PRODUCT, 71)
    req = replace(req, depth=6., parameters={'pose': 'canal-open'})
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    longer = author_document(replace(req, depth=10.))
    assert longer.metadata['ophaalbrug_rules']['deck_boards'] > doc.metadata['ophaalbrug_rules']['deck_boards']
    assert author_document(replace(req, seed=72)).metadata['ophaalbrug_rules']['lift_degrees'] != doc.metadata['ophaalbrug_rules']['lift_degrees']
    rod = next(p for p in doc.placements if p.role == 'rod')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != rod.id])
    assert [code for code, ok, *_ in rule_checks(damaged, None) if not ok] == ['complete_parallel_linkage']
