from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.bandstand import ACCESS, DECK, PRODUCT, STAIR, VARIANTS, Bandstand, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.service import author_document


@pytest.mark.parametrize('access,finish', list(product(ACCESS, VARIANTS)))
@pytest.mark.parametrize('w,h,d', [(6., 5., 6.), (12., 9., 12.), (8., 9., 9.4)])
def test_bandstand(access, finish, w, h, d):
    request = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=41,
                           variant=finish, parameters={'access': access})
    doc = author_document(request)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0., -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    assert all(check[1] for check in rule_checks(doc, None))
    stairs = [p for p in doc.placements if p.role == 'tread']
    assert len(stairs) == (8 if access == ACCESS[1] else 4)
    for p in stairs:
        assert p.dimensions[0] == pytest.approx(STAIR)
        assert p.dimensions[1] == pytest.approx(DECK*(p.parameters['step']+1)/4)
    # Rails on the stair faces must not bridge the entry.
    for p in doc.placements:
        if p.role in ('rail', 'baluster') and p.parameters['face'] in Bandstand(request).entries:
            assert abs(p.position[0])-p.dimensions[0]/2 >= STAIR/2-1e-8


def test_seed_growth_and_missing_member():
    req = roll_request(PRODUCT, 41)
    assert req == roll_request(PRODUCT, 41)
    assert Bandstand(req).roof != Bandstand(replace(req, seed=42)).roof
    small, large = [author_document(replace(req, width=w, depth=w)) for w in (6., 12.)]
    for role in ('boards', 'baluster', 'sheet'):
        assert sum(p.role == role for p in small.placements) < sum(p.role == role for p in large.placements)
    omit = next(p for p in small.placements if p.role == 'sheet')
    broken = replace(small, placements=[p for p in small.placements if p.id != omit.id])
    assert [name for name, ok, *_ in rule_checks(broken, None) if not ok] == ['complete_sheet']
