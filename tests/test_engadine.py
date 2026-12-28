from collections import Counter
from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.engadine import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent
from core.architecture.service import author_document


@pytest.mark.parametrize('w,h,d,pattern,variant', list(product(*SIZE.values(), PROFILES, VARIANTS)))
def test_engadine_envelope_and_reveals(w, h, d, pattern, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       seed=37, variant=variant, parameters={'ornament': pattern}))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    counts = Counter(p.role for p in doc.placements)
    bays = (counts['glass']+1)//2
    assert counts['door'] == 9
    assert counts['reveal'] == 4*bays
    assert counts['motif'] == bays*(5 if pattern == PROFILES[0] else 20)
    assert all(check[1] for check in rule_checks(doc, None))


def test_engadine_growth_repeatability_and_missing_reveal():
    req = BuildRequest(product=PRODUCT, width=6.4, depth=7., seed=37)
    short = author_document(req)
    assert short.fingerprint() == author_document(req).fingerprint()
    assert short.fingerprint() != author_document(replace(req, seed=38)).fingerprint()
    wide = author_document(replace(req, width=11.))
    deep = author_document(replace(req, depth=14.))
    count = lambda doc, role: sum(p.role == role for p in doc.placements)
    assert count(wide, 'glass') > count(short, 'glass')
    for role in ('rafter', 'slate'):
        assert count(deep, role) > count(short, role)
    for doc in (short, wide, deep):
        assert sum(p.dimensions[0] for p in doc.placements if p.role == 'door') == pytest.approx(1.193)
    pane = next(p for p in short.placements if p.role == 'glass')
    damaged = replace(short, placements=tuple(p for p in short.placements if not (
        p.role == 'reveal' and p.parameters['bay'] == pane.parameters['bay'])))
    assert not next(rule_checks(damaged, None))[1]
