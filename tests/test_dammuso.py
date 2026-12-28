from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.dammuso import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent
from core.architecture.service import author_document


@pytest.mark.parametrize('w,h,d,vault,variant', list(product(*SIZE.values(), PROFILES, VARIANTS)))
def test_dammuso_envelope(w, h, d, vault, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       parameters={'vault': vault}, variant=variant, seed=42))
    low, high = extent(doc.placements)
    assert low == pytest.approx((-w/2, 0, -d/2))
    assert high == pytest.approx((w/2, h, d/2))
    assert all(check[1] for check in rule_checks(doc, None))


def test_dammuso_growth_and_missing_members():
    req = BuildRequest(product=PRODUCT, depth=5.4, seed=42)
    short = author_document(req)
    assert short.fingerprint() == author_document(req).fingerprint()
    assert short.fingerprint() != author_document(replace(req, seed=43)).fingerprint()
    long = author_document(replace(req, depth=11))
    for role in ('vault', 'gutter'):
        parts = [p for p in short.placements if p.role == role]
        assert sum(p.role == role for p in long.placements) > len(parts)
        broken = replace(short, placements=tuple(p for p in short.placements if p.id != parts[0].id))
        assert [check[0] for check in rule_checks(broken, None) if not check[1]] == [
            f'dammuso_{role}_continuity']
