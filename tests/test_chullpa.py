from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build
from core.architecture.chullpa import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


@pytest.mark.parametrize('w,h,d,crown', list(product(*SIZE.values(), PROFILES)))
def test_envelope(w, h, d, crown):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=42,
                       variant=VARIANTS[PROFILES.index(crown)], parameters={'crown': crown})
    result = build(req)
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    lo, hi = extent(result.document.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2), abs=1e-6)
    assert hi == pytest.approx((w/2, h, d/2))
    for p in result.document.placements:
        if p.role == 'wall':
            assert abs(p.position[0])-p.dimensions[0]/2 > .50 or abs(p.position[2])-p.dimensions[2]/2 > .50
        if p.role == 'cap':
            assert min(w,d)-2 < max(p.dimensions) <= 3.2


def test_growth_seed_and_negative_control():
    req = BuildRequest(product=PRODUCT, seed=37, height=3.6, parameters={'crown': PROFILES[0]})
    short = author_document(req)
    assert short.fingerprint() == author_document(req).fingerprint()
    assert short.fingerprint() != author_document(replace(req, seed=38)).fingerprint()
    tall = author_document(replace(req, height=6.4))
    assert len(tall.placements) > len(short.placements)
    lintel = next(p for p in short.placements if p.role == 'lintel')
    x, y, z = lintel.position
    blocked = replace(lintel, position=(x, y-.5, z))
    broken = replace(short, placements=tuple(blocked if p.id == lintel.id else p for p in short.placements))
    assert [code for code, passed, *_ in rule_checks(broken, None) if not passed] == ['east_portal_clear']
    assert build(roll_request(PRODUCT, 37)).quality.status == 'pass'
