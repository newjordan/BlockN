from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.piedmulet import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('width,height,depth', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('flight,variant', tuple(product(PROFILES, VARIANTS)))
def test_envelope_and_rules(width, height, depth, flight, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=width, height=height,
                                       depth=depth, seed=52, variant=variant,
                                       parameters={'flight': flight}))
    low, high = extent(doc.placements)
    assert low == pytest.approx((-width/2, 0, -depth/2))
    assert high == pytest.approx((width/2, height, depth/2))
    assert all(passed for _, passed, *_ in rule_checks(doc, None))


def test_wider_tower_adds_holes_and_missing_roof_is_detected():
    request = roll_request(PRODUCT, 52)
    narrow, wide = [author_document(replace(request, width=w)) for w in SIZE['width']]
    assert narrow.fingerprint() == author_document(narrow.request).fingerprint()
    counts = [sum(p.role == 'lintel' for p in d.placements) for d in (narrow, wide)]
    assert counts[1] > counts[0]
    broken = replace(narrow, placements=[p for p in narrow.placements if p.role != 'tile'])
    assert not dict((code, passed) for code, passed, *_ in rule_checks(broken, None))['piedmulet_stepped_roof']
