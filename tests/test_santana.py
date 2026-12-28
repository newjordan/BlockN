from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent
from core.architecture.santana import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('w,h,d,profile,variant', list(product(*SIZE.values(), PROFILES, VARIANTS)))
def test_santana_envelope(w, h, d, profile, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       parameters={'gable': profile}, variant=variant, seed=42))
    low, high = extent(doc.placements)
    assert low == pytest.approx((-w/2, 0, -d/2))
    assert high == pytest.approx((w/2, h, d/2))
    assert sum(p.role == 'shutter' for p in doc.placements) == 4*(1+PROFILES.index(profile))
    assert all(check[1] for check in rule_checks(doc, None))


def test_santana_growth_and_missing_frame():
    req = BuildRequest(product=PRODUCT, depth=4.8, seed=42)
    short = author_document(req)
    long = author_document(replace(req, depth=9.6))
    assert short.fingerprint() == author_document(req).fingerprint()
    assert short.fingerprint() != author_document(replace(req, seed=43)).fingerprint()
    for role in ('rafter', 'collar', 'thatch'):
        assert sum(p.role == role for p in long.placements) > sum(p.role == role for p in short.placements)
    rafter = next(p for p in short.placements if p.role == 'rafter')
    damaged = replace(short, placements=tuple(p for p in short.placements if p.id != rafter.id))
    assert [check[0] for check in rule_checks(damaged, None) if not check[1]] == ['santana_paired_frames']
