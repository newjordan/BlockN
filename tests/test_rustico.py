from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent
from core.architecture.rustico import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('w,h,d,loft,variant', list(product(*SIZE.values(), PROFILES, VARIANTS)))
def test_rustico_envelope_and_options(w, h, d, loft, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       parameters={'loft': loft}, variant=variant, seed=73))
    low, high = extent(doc.placements)
    assert low == pytest.approx((-w/2, 0, -d/2))
    assert high == pytest.approx((w/2, h, d/2))
    assert all(c[1] for c in rule_checks(doc, None))
    assert any(p.role == 'shutter' for p in doc.placements) == (loft == PROFILES[1])


def test_rustico_growth_and_missing_slab():
    request = BuildRequest(product=PRODUCT, depth=5, seed=42)
    short = author_document(request)
    assert short.fingerprint() == author_document(request).fingerprint()
    assert short.fingerprint() != author_document(replace(request, seed=43)).fingerprint()
    long = author_document(replace(request, depth=11))
    slabs = lambda doc: [p for p in doc.placements if p.role == 'slab']
    assert len(slabs(long)) > len(slabs(short))
    slab = slabs(short)[0]
    broken = replace(short, placements=tuple(p for p in short.placements if p.id != slab.id))
    assert [c[0] for c in rule_checks(broken, None) if not c[1]] == ['piode_courses_-1']
