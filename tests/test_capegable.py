from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.capegable import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_homestead_envelope(w, h, d, profile):
    request = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                           variant=VARIANTS[PROFILES.index(profile)], parameters={'gable-profile': profile})
    result = build(request)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w,h,d), abs=1e-5)
    rules = result.document.metadata['capegable_rules']
    assert rules['gable_profile'] == profile
    assert rules['window_bays_per_elevation'] == (4 if w == 7 else 6)
    assert all(p.position[2] > 0 for p in result.document.placements if p.role == 'gable')


def test_replay_catalog_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23)
    doc = build_document(request)
    assert describe_product(PRODUCT)['architect_id'] == 'capegable'
    assert doc.fingerprint() == build_document(request).fingerprint()
    assert doc.fingerprint() != build_document(replace(request, seed=24)).fingerprint()
    stone = next(p for p in doc.placements if p.role == 'gable')
    pieces = [p for p in doc.placements if p != stone]
    for altered in (pieces, pieces+[replace(stone, position=(0,1,0))]):
        check = next(rule_checks(replace(doc, placements=altered), None))
        assert not check[1] and check[-1] == [stone.id]
