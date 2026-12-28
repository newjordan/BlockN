from collections import Counter
from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.crinklecrankle import COPINGS, GATE, PRODUCT, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


@pytest.mark.parametrize('coping,finish', list(product(COPINGS, VARIANTS)))
def test_wall(coping, finish):
    req = BuildRequest(product=PRODUCT, width=12, height=1.8, depth=2, seed=41,
                       variant=finish, parameters={'coping': coping})
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-6, 0, -1))
    assert hi == pytest.approx((6, 1.8, 1))
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    assert min(abs(p.position[0])-p.dimensions[0]/2 for p in doc.placements) == pytest.approx(GATE/2)
    caps = [p for p in doc.placements if p.role == 'coping']
    assert {p.substance for p in caps} == {'limestone' if coping == COPINGS[0] else 'fired-clay-brick'}
    assert min(p.position[2] for p in caps) < -.5 < .5 < max(p.position[2] for p in caps)
    rows = Counter(p.parameters['course'] for p in doc.placements if p.role == 'stretcher')
    assert rows[1] == rows[0]+2


def test_growth_seed_and_pier_check():
    req = roll_request(PRODUCT, 41)
    assert req == roll_request(PRODUCT, 41)
    req = replace(req, width=12, height=1.8, depth=1)
    a = author_document(req)
    b = author_document(replace(req, width=28))
    c = author_document(replace(req, seed=42))
    field = 'crinklecrankle_rules'
    assert b.metadata[field]['waves_per_run'] > a.metadata[field]['waves_per_run']
    assert b.metadata[field]['gate_clear_width'] == a.metadata[field]['gate_clear_width'] == GATE
    assert [p.position for p in a.placements if p.role == 'stretcher'] != [
        p.position for p in c.placements if p.role == 'stretcher']
    omit = next(p for p in a.placements if p.role == 'pier_cap')
    broken = replace(a, placements=[p for p in a.placements if p.id != omit.id])
    assert [name for name, ok, *_ in rule_checks(broken, None) if not ok] == ['terminated_runs']
