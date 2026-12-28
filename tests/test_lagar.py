from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent
from core.architecture.lagar import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('width,height,depth', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', tuple(product(PROFILES, VARIANTS)))
def test_envelope_and_working_clearance(width, height, depth, profile, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=width, height=height,
                                       depth=depth, seed=53, variant=variant,
                                       parameters={'press': profile}))
    low, high = extent(doc.placements)
    assert low == pytest.approx((-width/2, 0, -depth/2))
    assert high == pytest.approx((width/2, height, depth/2))
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    weight = next(p for p in doc.placements if p.role == 'weight')
    assert weight.position[0] == pytest.approx(-2.4 if profile == PROFILES[0] else 2.4)


def test_width_adds_bays_without_stretching_press():
    request = BuildRequest(product=PRODUCT, seed=53)
    narrow, wide = [author_document(replace(request, width=w)) for w in SIZE['width']]
    assert narrow.fingerprint() == author_document(narrow.request).fingerprint()
    def members(doc, role):
        return [(p.position, p.dimensions) for p in doc.placements if p.role == role]
    assert len(members(wide, 'post')) > len(members(narrow, 'post'))
    assert members(wide, 'lever') == members(narrow, 'lever')
    broken = replace(wide, placements=[p for p in wide.placements if p.role != 'screw'])
    assert not dict((code, ok) for code, ok, *_ in rule_checks(broken, None))['lagar_press_alignment']
