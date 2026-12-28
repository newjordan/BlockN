from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.bressan import CROWNS, PRODUCT, VARIANTS, Farmhouse, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.service import author_document


@pytest.mark.parametrize('crown,variant', list(product(CROWNS, VARIANTS)))
@pytest.mark.parametrize('w,h,d', [(7., 6.2, 10.), (11., 9., 22.)])
def test_envelope_and_construction(crown, variant, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=41,
                       parameters={'crown': crown}, variant=variant)
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0., -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    assert all(check[1] for check in rule_checks(doc, None))
    head, = [p for p in doc.placements if p.parameters.get('opening') == 'entry']
    assert head.dimensions[2] == pytest.approx(1.28)
    assert head.position[1]-head.dimensions[1]/2 == pytest.approx(2.38)


def test_seeded_growth_and_missing_pier():
    req = roll_request(PRODUCT, 91)
    assert req == roll_request(PRODUCT, 91)
    assert Farmhouse(req).layout() != Farmhouse(replace(req, seed=92)).layout()
    short, long = (author_document(replace(req, depth=d)) for d in (10., 22.))
    for role in ('glass', 'rafter', 'tile'):
        assert sum(p.role == role for p in long.placements) > sum(p.role == role for p in short.placements)
    pier = next(p for p in short.placements if p.role == 'pier')
    broken = replace(short, placements=[p for p in short.placements if p.id != pier.id])
    assert [check[0] for check in rule_checks(broken, None) if not check[1]] == ['four_open_lantern_corners']
