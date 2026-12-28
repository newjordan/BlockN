from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build
from core.architecture.caserio import Caserio, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
def test_envelope(w, h, d, profile, variant):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, variant=variant,
                                seed=42, parameters={'atari': profile}))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    lo, hi = extent(result.document.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2), abs=1e-6)
    assert hi == pytest.approx((w/2, h, d/2))
    lights = [p for p in result.document.placements if p.role == 'glass']
    assert len(lights) == 2
    for light in lights:
        assert light.dimensions[:2] == pytest.approx((.66, .69))


def test_seed_and_growth():
    req = BuildRequest(product=PRODUCT, seed=42, depth=9, parameters={'atari': 'central-post'})
    short = author_document(req)
    assert short.fingerprint() == author_document(req).fingerprint()
    assert Caserio(req).layout()[3] != Caserio(replace(req, seed=33)).layout()[3]
    long = author_document(replace(req, depth=15, variant=VARIANTS[1]))
    for role in ('rafter', 'tile', 'masonry'):
        assert sum(p.role == role for p in long.placements) > sum(p.role == role for p in short.placements)
    damaged = replace(short, placements=tuple(p for p in short.placements if p.role not in ('rafter','portal_post')))
    assert {row[0] for row in rule_checks(damaged, None) if not row[1]} == {'paired_rafters', 'atari_profile'}
    assert build(roll_request(PRODUCT, 37)).quality.status == 'pass'
