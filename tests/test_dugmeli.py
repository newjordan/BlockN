from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.dugmeli import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.service import author_document


@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_envelope_and_member_audits(profile, variant, w, h, d):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       variant=variant, seed=19, parameters={'lacing': profile}))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert not [(c.code, c.primitive_ids[:4]) for c in historic_checks(doc) if c.status == 'fail']


def test_seed_growth_profiles_and_missing_tie():
    request = roll_request(PRODUCT, 93)
    assert author_document(request).fingerprint() == author_document(request).fingerprint()
    base = BuildRequest(product=PRODUCT, width=7.2, height=7.6, depth=6,
                        parameters={'lacing': PROFILES[0]})
    small = author_document(base)
    long = author_document(replace(base, depth=16))
    close = author_document(replace(base, parameters={'lacing': PROFILES[1]}))
    def ties(doc):
        return [p for p in doc.placements if p.role == 'button']
    assert len(ties(long)) > len(ties(small))
    assert len(ties(close)) > len(ties(small))
    for doc in (small, long, close):
        assert all(max(p.dimensions) == pytest.approx(.6) for p in ties(doc))
    victim = ties(small)[0]
    damaged = replace(small, placements=[p for p in small.placements if p.id != victim.id])
    assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == ['through_ties']
