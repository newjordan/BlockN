from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.nagayamon import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_gate_limits(w, h, d, profile):
    request = BuildRequest(product=PRODUCT, seed=23, width=w, height=h, depth=d,
                           variant=VARIANTS[PROFILES.index(profile)], parameters={'gate-profile': profile})
    result = build(request)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    rules = result.document.metadata['nagayamon_rules']
    assert rules['opening_height'] >= 2.75
    assert len([p for p in result.document.placements if p.role == 'post']) == 4*(rules['wing_bays']+1)
    for p in result.document.placements:
        if p.role != 'flag':
            assert (abs(p.position[0])-p.dimensions[0]/2 >= rules['opening_width']/2-1e-7 or
                    p.position[1]-p.dimensions[1]/2 >= .13+rules['opening_height']-1e-7)


def test_gate_profiles_replay_and_damage():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'gate-profile': PROFILES[0]})
    doc = build_document(req)
    rules = doc.metadata['nagayamon_rules']
    assert describe_product(PRODUCT)['architect_id'] == 'nagayamon'
    assert doc.fingerprint() == build_document(req).fingerprint()
    assert doc.fingerprint() != build_document(replace(req, seed=24)).fingerprint()
    broad = build_document(replace(req, parameters={'gate-profile': PROFILES[1]}))
    assert broad.metadata['nagayamon_rules']['opening_width'] > rules['opening_width']
    assert build_document(replace(req, width=21)).metadata['nagayamon_rules']['wing_bays'] > rules['wing_bays']
    lintel = next(p for p in doc.placements if p.role == 'lintel')
    other = [p for p in doc.placements if p != lintel]
    for placements in (other, other+[replace(lintel, position=(0, 2, 0))]):
        check = next(rule_checks(replace(doc, placements=placements), None))
        assert not check[1] and check[-1] == [lintel.id]
