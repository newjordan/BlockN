from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.sebil import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_sebil_limits(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                variant=VARIANTS[PROFILES.index(profile)],
                                parameters={'grille-pattern': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w,h,d), abs=1e-5)
    doc = result.document
    bars = [p for p in doc.placements if p.role == 'grille']
    assert {p.parameters['face'] for p in bars} == {'front', 'left', 'right'}
    assert doc.metadata['sebil_rules']['rear_clearance'][1] >= 2.05
    for p in doc.placements:
        if p.position[2]+p.dimensions[2]/2 > d/2-.8+2e-6:
            assert (abs(p.position[0])-p.dimensions[0]/2 >= .54-2e-6
                    or p.position[1]+p.dimensions[1]/2 <= .14+2e-6
                    or p.position[1]-p.dimensions[1]/2 >= .14+2.05)


def test_catalog_seed_profile_and_damage():
    req = BuildRequest(product=PRODUCT, seed=23)
    doc = build_document(req)
    assert describe_product(PRODUCT)['architect_id'] == 'sebil'
    assert doc.fingerprint() == build_document(req).fingerprint()
    assert doc.metadata['sebil_rules']['front_opening'] != build_document(
        replace(req, seed=24)).metadata['sebil_rules']['front_opening']
    tall = build_document(replace(req, parameters={'grille-pattern': PROFILES[1]}))
    assert sum(p.role == 'grille' for p in tall.placements) < sum(p.role == 'grille' for p in doc.placements)
    bar = next(p for p in doc.placements if p.role == 'grille')
    remaining = [p for p in doc.placements if p.id != bar.id]
    for parts in (remaining, remaining+[replace(bar, position=(0, 1, 0))]):
        assert not next(rule_checks(replace(doc, placements=parts), None))[1]
