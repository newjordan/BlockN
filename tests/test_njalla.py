from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build
from core.architecture.historic import extent, roll_request
from core.architecture.njalla import DOOR_HEIGHT, DOOR_WIDTH, PRODUCT, PROFILES, SIZE, VARIANTS, Njalla, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('profile,variant', tuple(product(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_supported_envelopes(profile, variant, w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, variant=variant,
                                seed=42, parameters={'pole-shape': profile}))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
    doc = result.document
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    jambs = sorted((p for p in doc.placements if p.role == 'jamb'), key=lambda p: p.position[0])
    assert jambs[1].position[0]-jambs[0].position[0]-jambs[0].dimensions[0] == pytest.approx(DOOR_WIDTH)
    assert jambs[0].dimensions[1] == pytest.approx(DOOR_HEIGHT)
    pole, = (p for p in doc.placements if p.role == 'pole')
    assert pole.parameters['profile'] == profile


def test_seed_growth_and_missing_members():
    req = BuildRequest(product=PRODUCT, seed=42, width=2.4, height=4, depth=2.)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert Njalla(req).layout()[3] != Njalla(replace(req, seed=17)).layout()[3]
    longer = author_document(replace(req, depth=3.2))
    for role in ('roof_board', 'joist', 'rafter'):
        assert sum(p.role == role for p in longer.placements) > sum(p.role == role for p in doc.placements)
    damaged = replace(doc, placements=tuple(p for p in doc.placements if p.role not in ('pole', 'joist')))
    assert {check[0] for check in rule_checks(damaged, None) if not check[1]} == {
        'single_ground_support', 'complete_joist_stations'}
    assert build(roll_request(PRODUCT, 19)).quality.status == 'pass'
