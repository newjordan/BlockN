from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.service import author_document
from core.architecture.wheelhouse import DOOR, HEAD, PLANS, PRODUCT, VARIANTS, Wheelhouse, rule_checks


@pytest.mark.parametrize('plan,finish', list(product(PLANS, VARIANTS)))
@pytest.mark.parametrize('w,h,d', [(8., 4., 8.), (13., 6.3, 13.), (8., 5.2, 13.), (13., 5.2, 8.)])
def test_wheelhouse_geometry(plan, finish, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=41,
                       variant=finish, parameters={'plan': plan})
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0., -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    assert all(check[1] for check in rule_checks(doc, None))
    rules = doc.metadata['wheelhouse_rules']
    assert rules['entrance'] == [DOOR, HEAD]
    assert rules['aisle_clearance_min'] == (.62 if plan == PLANS[0] else 0.)
    assert len({p.parameters['bay'] for p in doc.placements if p.role == 'pier'}) == rules['radial_bays']


def test_seed_growth_and_missing_members():
    req = roll_request(PRODUCT, 41)
    assert roll_request(PRODUCT, 41) == req
    assert Wheelhouse(req).layout[2] != Wheelhouse(replace(req, seed=42)).layout[2]
    a, b = [Wheelhouse(replace(req, width=x, depth=x)) for x in (8., 13.)]
    assert a.layout[3] < b.layout[3]
    assert a.bundle_count(a.layout[0]) < b.bundle_count(b.layout[0])
    doc = author_document(req)
    removed = {next(p.id for p in doc.placements if p.role == role) for role in ('pier', 'thatch')}
    broken = replace(doc, placements=[p for p in doc.placements if p.id not in removed])
    assert [check[0] for check in rule_checks(broken, None) if not check[1]] == ['complete_thatch', 'radial_bond']
