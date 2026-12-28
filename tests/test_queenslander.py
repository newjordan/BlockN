from dataclasses import replace
from itertools import product
from math import ceil

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.queenslander import PRODUCT, PROFILES, SIZE, VARIANTS, Queenslander, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('width,height,depth', tuple(product(*SIZE.values())))
def test_envelope_and_wraparound_roof(profile, variant, width, height, depth):
    req = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                       seed=42, variant=variant, parameters={'stumps': profile})
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-width/2, 0, -depth/2))
    assert hi == pytest.approx((width/2, height, depth/2))
    _, _, _, deck, _, _ = Queenslander(req).layout()
    assert deck == (1.45 if profile == 'high-stumps' else .95)
    assert sum(p.role == 'tread' for p in doc.placements) == ceil(deck/.185)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    for side in ('left', 'right'):
        # Both long hip faces extend continuously from their eaves to the ridge.
        sheet = [p for p in doc.placements if p.role == 'sheet'
                 and p.parameters['tier'] == 'hip' and p.parameters['face'] == side]
        assert extent(sheet)[1][1] == pytest.approx(height)
        assert extent(sheet)[1][2]-extent(sheet)[0][2] == pytest.approx(depth-2.35-2*1.77)


def test_bay_growth_rolling_and_missing_members():
    req = BuildRequest(product=PRODUCT, seed=42)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert doc.fingerprint() != author_document(replace(req, seed=43)).fingerprint()
    deep = author_document(replace(req, depth=19))
    assert sum(p.role == 'stump' for p in deep.placements) > sum(p.role == 'stump' for p in doc.placements)
    assert [p.dimensions for p in deep.placements if p.role == 'door'] == [p.dimensions for p in doc.placements if p.role == 'door']
    assert all(check[1] for check in rule_checks(author_document(roll_request(PRODUCT, 63)), None))
    damaged = replace(doc, placements=[p for p in doc.placements if p.role != 'tread' and not
                      (p.role == 'sheet' and p.parameters['face'] == 'front')])
    assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == ['broken_pitch_roof', 'entry_flight']
