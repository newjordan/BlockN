from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import extent, roll_request
from core.architecture.palheiro import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('profile,finish', tuple(product(PROFILES, VARIANTS)))
def test_quality(profile, finish):
    result = build(BuildRequest(product=PRODUCT, variant=finish, parameters={'stripes': profile}))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    boards = [p for p in result.document.placements if p.role == 'board']
    assert max(p.parameters['stripe'] for p in boards) > 3
    assert max(p.dimensions[1] for p in boards) > 1 if profile == PROFILES[0] else all(
        p.dimensions[1] <= .18+1e-8 for p in boards)


@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('profile', PROFILES)
def test_envelope(w, h, d, profile):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       seed=41, parameters={'stripes': profile}))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert all(check[1] for check in rule_checks(doc, None))


def test_catalog_seed_and_growth():
    assert describe_product(PRODUCT)['architect_id'] == 'palheiro'
    req = roll_request(PRODUCT, 41)
    assert req == roll_request(PRODUCT, 41)
    short, long = [author_document(replace(req, depth=d)) for d in SIZE['depth']]
    assert short.fingerprint() == author_document(short.request).fingerprint()
    assert short.fingerprint() != author_document(replace(short.request, seed=42)).fingerprint()
    assert sum(p.role == 'pile' for p in long.placements) > sum(p.role == 'pile' for p in short.placements)
    board = next(p for p in short.placements if p.role == 'board')
    blocked = replace(board, position=(0, 1.2, SIZE['depth'][0]/2-.48))
    assert not next(rule_checks(replace(short, placements=[*short.placements, blocked]), None))[1]
