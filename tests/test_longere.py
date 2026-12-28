from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent
from core.architecture.longere import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('w,h,d,plan,variant', list(product(*SIZE.values(), PROFILES, VARIANTS)))
def test_longere_extremes(w, h, d, plan, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       variant=variant, parameters={'plan': plan}, seed=23))
    low, high = extent(doc.placements)
    assert low == pytest.approx((-w/2, 0, -d/2))
    assert high == pytest.approx((w/2, h, d/2))
    assert {p.parameters['end'] for p in doc.placements if p.role == 'cap'} == {-1, 1}
    assert all(check[1] for check in rule_checks(doc, None))


def test_longere_growth_and_repeatability():
    req = BuildRequest(product=PRODUCT, depth=9, seed=23)
    doc = author_document(req)
    long = author_document(replace(req, depth=21))
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert doc.fingerprint() != author_document(replace(req, seed=24)).fingerprint()
    for role in ('shutter', 'rafter', 'slate'):
        assert sum(p.role == role for p in long.placements) > sum(p.role == role for p in doc.placements)
    damaged = replace(doc, placements=tuple(p for p in doc.placements if p.role != 'lintel'))
    assert not next(rule_checks(damaged, None))[1]
