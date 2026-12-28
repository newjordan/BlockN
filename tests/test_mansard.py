from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.mansard import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_mansard_envelope(w, h, d, profile):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                       variant=VARIANTS[PROFILES.index(profile)], parameters={'dormers': profile})
    result = build(req)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    doc = result.document
    rules = doc.metadata['mansard_rules']
    assert rules['lower_pitch'] > 2 * rules['upper_pitch']
    lights = [p for p in doc.placements if p.role == 'glazing' and 'bay' in p.parameters]
    assert len(lights) == 2 * rules['bays']
    for slate in (p for p in doc.placements if p.role == 'slate' and p.parameters['cut']):
        for light in lights:
            if light.parameters['side'] == slate.parameters['side']:
                assert abs(slate.position[2]-light.position[2]) >= (slate.dimensions[2]+light.dimensions[2])/2


def test_catalog_replay_and_missing_cheek():
    req = BuildRequest(product=PRODUCT, seed=23)
    doc = build_document(req)
    assert describe_product(PRODUCT)['architect_id'] == 'mansard'
    assert doc.fingerprint() == build_document(req).fingerprint()
    assert doc.fingerprint() != build_document(replace(req, seed=24)).fingerprint()
    part = next(p for p in doc.placements if p.role == 'cheek')
    remaining = [p for p in doc.placements if p != part]
    for parts in (remaining, remaining + [replace(part, position=(0, 0, 0))]):
        check = next(rule_checks(replace(doc, placements=parts), None))
        assert not check[1] and check[-1] == [part.id]
