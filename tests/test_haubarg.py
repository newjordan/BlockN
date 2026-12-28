from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.haubarg import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


@pytest.mark.parametrize('entry,finish', list(product(PROFILES, VARIANTS)))
def test_entry_and_finish_are_independent(entry, finish):
    doc = author_document(BuildRequest(product=PRODUCT, variant=finish, parameters={'entry': entry}))
    assert all(c[1] for c in rule_checks(doc, None))
    sign = 1 if entry == PROFILES[0] else -1
    lintel, = [p for p in doc.placements if p.role == 'lintel' and p.dimensions[0] > 3]
    assert lintel.position[2]*sign > 0
    assert lintel.dimensions[0] == pytest.approx(3.02)
    assert {p.substance for p in doc.placements} == {'granite', 'oak', 'thatch', 'fired-clay-brick'}


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_envelope_corners(w, h, d):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=44))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert all(c[1] for c in rule_checks(doc, None))


def test_seed_scaling_and_missing_frame():
    assert describe_product(PRODUCT)['architect_id'] == 'haubarg'
    req = roll_request(PRODUCT, 44)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    other = author_document(replace(req, seed=45))
    assert [p.position for p in doc.placements if p.role == 'post'] != [
        p.position for p in other.placements if p.role == 'post']
    narrow, wide = [author_document(replace(req, width=w)) for w in SIZE['width']]
    assert len(wide.placements) > len(narrow.placements)
    damaged = replace(doc, placements=[p for p in doc.placements if p.role != 'post'])
    assert not next(rule_checks(damaged, None))[1]


def test_quality():
    result = build(BuildRequest(product=PRODUCT, seed=44))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
