from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.toplar import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_toplar_envelope(w, h, d, profile):
    request = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                           variant=VARIANTS[PROFILES.index(profile)], parameters={'drying-pattern': profile})
    result = build(request)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    doc = result.document
    rules = doc.metadata['toplar_rules']
    assert rules['loft_height'] > 2.5
    assert sum(p.role == 'foot' for p in doc.placements) == 2*(rules['bays']+1)
    rails = [p for p in doc.placements if p.role == 'rail']
    assert len(rails) == 2*rules['bays']*rules['drying_rails_per_bay']
    assert all(p.dimensions[2] < 3 for p in rails)
    for p in doc.placements:
        # The end-to-end ground aisle remains open, including below the braces.
        assert (abs(p.position[0])-p.dimensions[0]/2 >= .6 or
                p.position[1]-p.dimensions[1]/2 >= 2.2)


def test_catalog_replay_choices_and_damage():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'drying-pattern': PROFILES[0]})
    doc = build_document(req)
    assert describe_product(PRODUCT)['architect_id'] == 'toplar'
    assert doc.fingerprint() == build_document(req).fingerprint()
    assert doc.fingerprint() != build_document(replace(req, seed=24)).fingerprint()
    open_rack = build_document(replace(req, parameters={'drying-pattern': PROFILES[1]}))
    assert sum(p.role == 'rail' for p in open_rack.placements) < sum(p.role == 'rail' for p in doc.placements)
    assert next(p for p in doc.placements if p.role == 'covering').substance == 'clay-roof-tile'
    shingle_doc = build_document(replace(req, variant=VARIANTS[1]))
    assert next(p for p in shingle_doc.placements if p.role == 'covering').substance == 'oak'
    brace = next(p for p in doc.placements if p.role == 'brace')
    remaining = [p for p in doc.placements if p.id != brace.id]
    for altered in (remaining, remaining + [replace(brace, position=(0, 0, 0))]):
        check = next(rule_checks(replace(doc, placements=altered), None))
        assert not check[1] and check[-1] == [brace.id]
