from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.charleston import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.service import author_document


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_envelope_and_piazza(profile, variant, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, variant=variant,
                       seed=71, parameters={'piazza': profile})
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    rules = doc.metadata['charleston_rules']
    assert rules['levels'] == (3 if h >= 10 else 2)
    posts = [p for p in doc.placements if p.role == 'post']
    assert len(posts) == (rules['longitudinal_bays']+1)*rules['levels']
    sign = 1 if profile == PROFILES[0] else -1
    assert all(sign*p.position[0] > 0 for p in posts)
    assert len([p for p in doc.placements if p.role == 'glass' and p.parameters.get('street')]) == 2*rules['levels']
    assert all(check[1] for check in rule_checks(doc, None))


def test_growth_seed_and_damage():
    req = BuildRequest(product=PRODUCT, width=7.2, height=8.8, depth=9, seed=71)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    rolled = author_document(roll_request(PRODUCT, 16))
    assert all(check[1] for check in rule_checks(rolled, None))
    long = author_document(replace(req, depth=19))
    assert long.metadata['charleston_rules']['longitudinal_bays'] > doc.metadata['charleston_rules']['longitudinal_bays']
    i = next(i for i,p in enumerate(doc.placements) if p.role == 'decking')
    damaged = replace(doc, placements=doc.placements[:i]+doc.placements[i+1:])
    assert [c[0] for c in rule_checks(damaged,None) if not c[1]] == ['continuous_side_piazza']
