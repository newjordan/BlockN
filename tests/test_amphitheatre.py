from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.amphitheatre import Amphitheatre, PRODUCT, REGISTERS, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.service import author_document


@pytest.mark.parametrize('register,variant', list(product(REGISTERS, VARIANTS)))
def test_elliptical_arena(register, variant):
    w, h, d = (24, 6.6, 32) if variant == VARIANTS[0] else (38, 9, 50)
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=41,
                       variant=variant, parameters={'register': register})
    doc = author_document(req)
    low, high = extent(doc.placements)
    assert low == pytest.approx((-w/2, 0, -d/2))
    assert high == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    assert all(check[1] for check in rule_checks(doc, None))
    lower = [p for p in doc.placements if p.role == 'voussoir' and p.parameters['register'] == 0]
    axial = [p for p in lower if p.parameters['axial'] and p.parameters['keystone']]
    assert len(axial) == 2
    assert all(p.position[0] == pytest.approx(0, abs=1e-8) for p in axial)
    assert sum(p.role == 'arena_step' for p in doc.placements) == 48
    broken = replace(doc, placements=[p for p in doc.placements if p.id != axial[0].id])
    assert [check[0] for check in rule_checks(broken, None) if not check[1]] == ['arcade_rhythm']


def test_seed_and_growth():
    req = roll_request(PRODUCT, 41)
    assert req == roll_request(PRODUCT, 41)
    assert Amphitheatre(req).layout()[2] != Amphitheatre(replace(req, seed=42)).layout()[2]
    small = Amphitheatre(replace(req, width=24, height=7, depth=32)).layout()
    big = Amphitheatre(replace(req, width=38, height=7, depth=50)).layout()
    assert small[0] < big[0] and small[-1] < big[-1]
