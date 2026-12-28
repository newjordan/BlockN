from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document
from core.architecture.umgebinde import PRODUCT, SIZE, PROFILES, VARIANTS, rule_checks


@pytest.mark.parametrize('w,h,d,profile,finish', list(product(*SIZE.values(), PROFILES, VARIANTS)))
def test_envelope_and_frame(w, h, d, profile, finish):
    doc = author_document(BuildRequest(product=PRODUCT, seed=41, width=w, height=h, depth=d,
                                       variant=finish, parameters={'bracing': profile}))
    low, high = extent(doc.placements)
    assert high-low == pytest.approx((w, h, d))
    assert all(check[1] for check in rule_checks(doc, None))


def test_length_adds_bays_and_roll_is_reproducible():
    req = roll_request(PRODUCT, 73)
    short, long = [author_document(replace(req, depth=d)) for d in SIZE['depth']]
    assert short.fingerprint() == author_document(short.request).fingerprint()
    assert short.fingerprint() != author_document(replace(short.request, seed=74)).fingerprint()
    assert sum(p.role == 'post' for p in long.placements) > sum(p.role == 'post' for p in short.placements)
    broken = replace(short, placements=[p for p in short.placements if p.role != 'post'])
    assert not next(rule_checks(broken, None))[1]
