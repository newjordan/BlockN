from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document
from core.architecture.yagura import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks


@pytest.mark.parametrize('w,h,d,profile,variant', list(product(*SIZE.values(), PROFILES, VARIANTS)))
def test_envelope_and_rules(w, h, d, profile, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       variant=variant, seed=44, parameters={'monitor': profile}))
    low, high = extent(doc.placements)
    assert high-low == pytest.approx((w,h,d))
    assert all(check[1] for check in rule_checks(doc, None))
    assert {p.substance for p in doc.placements} == {'softwood','granite','lime-plaster','clay-roof-tile'}


def test_seeded_roll_and_damage_detection():
    assert describe_product(PRODUCT)['architect_id'] == 'yagura'
    req = roll_request(PRODUCT, 62)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert doc.placements != author_document(replace(req, seed=63)).placements
    small, large = [author_document(replace(req, depth=d)) for d in SIZE['depth']]
    assert sum(p.role == 'louver' for p in large.placements) > sum(p.role == 'louver' for p in small.placements)
    parts = list(doc.placements)
    parts.remove(next(p for p in parts if p.role == 'louver'))
    assert not next(rule_checks(replace(doc, placements=parts), None))[1]


@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
def test_compiles(profile, variant):
    result = build(BuildRequest(product=PRODUCT, variant=variant, parameters={'monitor': profile}))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
