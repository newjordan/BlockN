from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.shoro import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_shoro_limits(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                variant=VARIANTS[PROFILES.index(profile)],
                                parameters={'eave-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w,h,d), abs=1e-5)
    parts = result.document.placements
    assert sum(p.role == 'foot' for p in parts) == 4
    assert {(p.parameters['side'], p.parameters['slope']) for p in parts if p.role == 'rafter'} == {
        (-1, 0), (-1, 1), (1, 0), (1, 1)}
    bell = next(p for p in parts if p.role == 'bell')
    striker = next(p for p in parts if p.role == 'striker')
    assert striker.position[2]-striker.dimensions[2]/2-bell.dimensions[2]/2 == pytest.approx(.12)
    assert bell.position[1]-bell.dimensions[1]/2 > 1.4
    for p in parts:
        # Clear walk-up zone beneath the overhanging roof at the front.
        if p.position[2]-p.dimensions[2]/2 > d/2-.43:
            assert p.position[1]-p.dimensions[1]/2 > 2.4


def test_catalog_replay_and_damage():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'eave-profile': PROFILES[0]})
    original = build_document(req)
    assert describe_product(PRODUCT)['architect_id'] == 'shoro'
    assert original.fingerprint() == build_document(req).fingerprint()
    rules = original.metadata['shoro_rules']
    assert rules['bell_diameter'] != build_document(replace(req, seed=24)).metadata['shoro_rules']['bell_diameter']
    deep = build_document(replace(req, parameters={'eave-profile': PROFILES[1]}))
    assert rules['eave_height'] < deep.metadata['shoro_rules']['eave_height']
    bell = next(p for p in original.placements if p.role == 'bell')
    # No bottom cap: the lip mouth is an annular face, not a disk.
    vertices = bell.parameters['vertices']
    bottom = min(v[1] for v in vertices)
    assert all(v[0]**2+v[2]**2 > .1 for v in vertices if abs(v[1]-bottom) < 1e-6)
    others = [p for p in original.placements if p.id != bell.id]
    for parts in (others, others+[replace(bell, position=(0, 2, 0))]):
        assert not next(rule_checks(replace(original, placements=parts), None))[1]
