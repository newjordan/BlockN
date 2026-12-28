from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.masonry import ashlar_checks
from core.architecture.members import oversized
from core.architecture.service import author_document
from core.architecture.tighremt import (CROWNS, ENTRY_HEIGHT, ENTRY_WIDTH, PRODUCT, SIZE,
                                        Tighremt, VARIANTS, rule_checks)


@pytest.mark.parametrize('crown,variant', list(product(CROWNS, VARIANTS)))
@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_envelopes(crown, variant, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, variant=variant,
                       seed=42, parameters={'crown': crown})
    doc = author_document(req)
    low, high = extent(doc.placements)
    assert low == pytest.approx((-w/2, 0, -d/2))
    assert high == pytest.approx((w/2, h, d/2))
    assert all(c[1] for c in rule_checks(doc, None))
    assert not oversized(doc.placements)
    assert all(c.status == 'pass' for c in ashlar_checks(doc))
    crowns = [p for p in doc.placements if p.role == 'crown']
    assert len(crowns) == (32 if crown == CROWNS[0] else 16)
    assert max(abs(p.position[0])+p.dimensions[0]/2 for p in crowns) < w/2-.20
    for line in ('outer', 'inner'):
        jamb_side = [p for p in doc.placements if p.role == 'wing' and p.parameters['face'] == 'front'
                     and p.parameters['line'] == line and p.position[1] < ENTRY_HEIGHT]
        assert min(abs(p.position[0])-p.dimensions[0]/2 for p in jamb_side) == pytest.approx(ENTRY_WIDTH/2)


def test_growth_seed_and_rule_failures():
    req = BuildRequest(product=PRODUCT, width=10, height=9, depth=12, seed=42)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert Tighremt(req).layout() != Tighremt(replace(req, seed=17)).layout()
    assert len(author_document(replace(req, width=20)).placements) > len(doc.placements)
    assert all(c[1] for c in rule_checks(author_document(roll_request(PRODUCT, 81)), None))
    blank = [p for p in doc.placements if p.parameters.get('tower') != '-1:-1']
    beam = next(p for p in blank if p.role == 'lintel' and p.parameters['face'] == 'front')
    intrusive = replace(beam, position=(0, 1, 0))
    damaged = replace(doc, placements=[*blank, intrusive])
    assert {c[0] for c in rule_checks(damaged, None) if not c[1]} == {
        'four_crowned_towers', 'open_courtyard', 'clear_entry_passage'}
