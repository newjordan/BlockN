from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.joglo import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_joglo_frame(w, h, d, profile):
    idx = PROFILES.index(profile)
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                       variant=VARIANTS[idx], parameters={'beam-stack': profile})
    result = build(req)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    doc = result.document
    rules = doc.metadata['joglo_rules']
    stack = [p for p in doc.placements if p.role == 'tier']
    assert len(stack) == 4*(3+2*idx)
    centre_x, centre_z = rules['principal_post_centres']
    posts = [p for p in doc.placements if p.role == 'post']
    assert sum(abs(p.position[0]) == pytest.approx(centre_x/2) and
               abs(p.position[2]) == pytest.approx(centre_z/2) for p in posts) == 4
    assert all(abs(p.position[0])-p.dimensions[0]/2 > .9 for p in posts
               if abs(p.position[2]) < centre_z/2)
    assert rules['clear_central_height'] >= 2.65
    assert rules['crown_rise'] > rules['shoulder_height']-rules['skirt_eave']


def test_catalog_replay_and_damaged_stack():
    req = BuildRequest(product=PRODUCT, seed=23)
    doc = build_document(req)
    assert describe_product(PRODUCT)['architect_id'] == 'joglo'
    assert doc.fingerprint() == build_document(req).fingerprint()
    assert doc.fingerprint() != build_document(replace(req, seed=24)).fingerprint()
    beam = next(p for p in doc.placements if p.role == 'tier')
    remaining = [p for p in doc.placements if p != beam]
    for altered in (remaining, remaining + [replace(beam, position=(0, 0, 0))]):
        check = next(rule_checks(replace(doc, placements=altered), None))
        assert not check[1] and check[-1] == [beam.id]
