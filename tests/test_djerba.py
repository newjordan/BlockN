from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.djerba import HALF_DOOR, HEAD, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_chamber_envelopes(w, h, d, profile):
    request = BuildRequest(product=PRODUCT, seed=43, width=w, height=h, depth=d,
                           variant=VARIANTS[profile == PROFILES[0]], parameters={'cupola': profile})
    doc = author_document(request)
    low, high = extent(doc.placements)
    assert high-low == pytest.approx((w, h, d))
    assert all(check[1] for check in rule_checks(doc, None))
    assert all(p.position[1]-p.dimensions[1]/2 == pytest.approx(HEAD)
               and p.dimensions[0] > 2*HALF_DOOR for p in doc.placements if p.role == 'lintel')


def test_seeded_roll_and_length_add_chambers():
    request = roll_request(PRODUCT, 61)
    short, long = [author_document(replace(request, depth=d)) for d in SIZE['depth']]
    assert short.fingerprint() == author_document(short.request).fingerprint()
    assert short.fingerprint() != author_document(replace(short.request, seed=62)).fingerprint()
    assert sum(p.role == 'crown' for p in long.placements) > sum(p.role == 'crown' for p in short.placements)
    broken = replace(short, placements=[p for p in short.placements if p.role != 'crown'])
    assert not next(rule_checks(broken, None))[1]
