from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.boyko import Boyko, PRODUCT, PROFILES, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.service import author_document


@pytest.mark.parametrize('tents,finish', list(product(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', [(6.,8.,12.), (11.,15.,23.)])
def test_chambers_at_envelope_extrema(tents, finish, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, variant=finish,
                       seed=19, parameters={'tents': tents})
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0., -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert [row[-1] for row in Boyko(req).layout()] == [2, 3 + (tents == PROFILES[1]), 2]
    assert all(check[1] for check in rule_checks(doc, None))
    assert not oversized(doc.placements)
    portals = [p for p in doc.placements if p.parameters.get('portal')]
    assert len(portals) == 3
    for p in portals:
        assert p.dimensions[0] == pytest.approx(1.18)
        assert p.position[1] - p.dimensions[1]/2 == pytest.approx(2.15)


def test_seed_and_missing_slope():
    req = roll_request(PRODUCT, 31)
    assert req == roll_request(PRODUCT, 31)
    def windows(depth):
        return sum(p.role == 'glass' for p in author_document(replace(req, depth=depth)).placements)
    assert windows(23.) > windows(12.)
    doc = author_document(req)
    damaged = replace(doc, placements=[p for p in doc.placements if not (
        p.role == 'shingle' and p.parameters['chamber'] == 'nave' and
        p.parameters['tier'] == 0 and p.parameters['face'] == 0)])
    assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == ['complete_tents']
