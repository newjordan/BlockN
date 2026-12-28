from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document
from core.architecture.telemarkloft import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks


@pytest.mark.parametrize('profile,finish', list(product(PROFILES, VARIANTS)))
def test_controls_compile(profile, finish):
    result = build(BuildRequest(product=PRODUCT, variant=finish, parameters={'stair': profile}))
    assert result.quality.status == 'pass', [(c.code, c.message) for c in result.quality.checks if c.status == 'fail']
    doc = result.document
    assert {p.substance for p in doc.placements if p.role == 'cover'} == {
        'slate' if finish == VARIANTS[0] else 'softwood'}
    steps = [p for p in doc.placements if p.role == 'tread']
    assert steps[0].position[0] < 0 if profile == PROFILES[0] else steps[0].position[0] > 0
    damaged = replace(doc, placements=[p for p in doc.placements if p.role != 'tread'])
    assert not next(rule_checks(damaged, None))[1]


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_envelope_corners(w, h, d):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=44))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert all(c[1] for c in rule_checks(doc, None))


def test_seed_and_bay_growth():
    assert describe_product(PRODUCT)['architect_id'] == 'telemarkloft'
    req = roll_request(PRODUCT, 44)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert doc.fingerprint() != author_document(replace(req, seed=45)).fingerprint()
    narrow, wide = [author_document(replace(req, width=w)) for w in SIZE['width']]
    assert sum(p.role == 'joist' for p in wide.placements) > sum(p.role == 'joist' for p in narrow.placements)
