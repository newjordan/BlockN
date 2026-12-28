from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.canarian import PRODUCT, SIZE, PROFILES, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


@pytest.mark.parametrize('w,h,d,parapet,finish', list(product(*SIZE.values(), PROFILES, VARIANTS)))
def test_balcony_envelopes(w,h,d,parapet,finish):
    req = BuildRequest(product=PRODUCT,width=w,height=h,depth=d,seed=51,
                       variant=finish,parameters={'parapet':parapet})
    doc = author_document(req)
    low, high = extent(doc.placements)
    assert high-low == pytest.approx((w,h,d))
    assert all(c[1] for c in rule_checks(doc,None))
    roles = {p.role for p in doc.placements}
    assert ('baluster' in roles, 'apron' in roles) == (parapet == PROFILES[0], parapet == PROFILES[1])


def test_width_adds_bays_and_missing_bearing_fails():
    req = roll_request(PRODUCT, 51)
    narrow, wide = [author_document(replace(req,width=w)) for w in SIZE['width']]
    assert narrow.fingerprint() == author_document(narrow.request).fingerprint()
    posts = lambda doc: [p for p in doc.placements if p.role == 'post']
    assert len(posts(wide)) > len(posts(narrow))
    broken = replace(narrow,placements=[p for p in narrow.placements if p != posts(narrow)[0]])
    assert not next(rule_checks(broken,None))[1]
