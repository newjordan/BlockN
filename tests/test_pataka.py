from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.pataka import DOOR, PORCHES, PRODUCT, VARIANTS, Pataka, rule_checks
from core.architecture.quality import _envelope_connectivity_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('porch,finish', list(product(PORCHES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', [(3., 4., 4.), (6., 7., 8.), (6., 4., 8.)])
def test_structure(porch, finish, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=41,
                       variant=finish, parameters={'porch': porch})
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0., -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    assert all(check.status == 'pass' for check in _envelope_connectivity_checks(doc, 'pataka'))
    assert any(p.role == 'screen' for p in doc.placements) == (porch == PORCHES[1])
    _, front, _, deck, _ = Pataka(req).layout()
    for p in doc.placements:
        if p.role == 'screen':
            assert abs(p.position[0])-p.dimensions[0]/2 > DOOR[0]/2
            assert p.position[2]+p.dimensions[2]/2 < front
        elif p.role == 'lintel':
            assert p.position[1]-p.dimensions[1]/2 == pytest.approx(deck+DOOR[1])


def test_seed_growth_and_audit():
    req = roll_request(PRODUCT, 41)
    assert roll_request(PRODUCT, 41) == req
    assert Pataka(req).layout() != Pataka(replace(req, seed=42)).layout()
    docs = [author_document(replace(req, depth=d)) for d in (4., 8.)]
    for role in ('post', 'rafter', 'bundle'):
        assert sum(p.role == role for p in docs[0].placements) < sum(p.role == role for p in docs[1].placements)
    small = docs[0]
    omit = next(p for p in small.placements if p.role == 'post')
    broken = replace(small, placements=[p for p in small.placements if p.id != omit.id])
    assert [name for name, ok, *_ in rule_checks(broken, None) if not ok] == ['paired_post_stations']
