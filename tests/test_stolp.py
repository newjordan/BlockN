from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.stolp import PRODUCT, PROFILES, SIZE, VARIANTS, Stolp, build_document, rule_checks


def request(profile, size=(10.5, 9.2, 13.5), variant=VARIANTS[0]):
    return BuildRequest(product=PRODUCT, width=size[0], height=size[1], depth=size[2], seed=71,
                        variant=variant, parameters={'plan': profile})


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('size', tuple(product(*SIZE.values())))
def test_envelope(profile, variant, size):
    req = request(profile, size, variant)
    doc = build_document(req)
    w,h,d = size
    low, high = extent(doc.placements)
    assert low == pytest.approx((-w/2, 0., -d/2), abs=1e-6)
    assert high == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    assert all(c[1] for c in rule_checks(doc, None))
    assert {p.parameters['face'] for p in doc.placements if p.role == 'tile'} == {
        'long--1', 'long-1', 'hip--1', 'hip-1'}


def test_growth_roll_and_damage():
    req = request(PROFILES[1])
    doc = build_document(req)
    assert doc.fingerprint() == build_document(req).fingerprint()
    assert Stolp(req).layout() != Stolp(replace(req, seed=32)).layout()
    long = build_document(replace(req, depth=16.))
    for role in ('wall', 'tile'):
        assert sum(p.role == role for p in long.placements) > sum(p.role == role for p in doc.placements)
    assert all(c[1] for c in rule_checks(build_document(roll_request(PRODUCT, 13)), None))
    column = next(p for p in doc.placements if p.role == 'post')
    _,z,_,_,wagon,_ = Stolp(req).layout()
    obstruction = replace(column, id='test.obstruction', role='wall', position=(wagon, 1., -z))
    broken = replace(doc, placements=[p for p in doc.placements if p != column]+[obstruction])
    assert [c[0] for c in rule_checks(broken, None) if not c[1]] == [
        'stolp_four_post_core', 'stolp_wagon_clearance']
