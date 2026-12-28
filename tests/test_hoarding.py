from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, describe_product
from core.architecture.hoarding import PRODUCT, PROFILES, SIZE, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_size_and_gallery_rules(w, h, d, profile):
    doc = build_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                      seed=23, parameters={'screen-profile': profile}))
    rules = doc.metadata['hoarding_rules']
    members = doc.placements
    for axis, bounds in enumerate(((-w/2, w/2), (0, h), (-d/2, d/2))):
        assert min(p.position[axis]-p.dimensions[axis]/2 for p in members) == pytest.approx(bounds[0], abs=2e-6)
        assert max(p.position[axis]+p.dimensions[axis]/2 for p in members) == pytest.approx(bounds[1], abs=2e-6)
    braces = [p for p in members if p.role == 'brace']
    joists = [p for p in members if p.role == 'joist']
    assert len(braces) == len(joists) == rules['bays']+1
    assert rules['gallery_depth'] == pytest.approx(1.52)
    assert sum(p.role == 'shutter' for p in members) == (rules['bays'] if profile == PROFILES[1] else 0)
    for a, b in zip(joists, joists[1:]):
        mid = (a.position[0]+b.position[0])/2
        y = rules['gallery_elevation']+1.2
        assert not any(p.role in ('screen', 'post', 'shutter') and
                       abs(p.position[0]-mid) < p.dimensions[0]/2 and
                       abs(p.position[1]-y) < p.dimensions[1]/2 for p in members)


def test_catalog_replay_and_damage():
    assert describe_product(PRODUCT)['architect_id'] == 'hoarding'
    req = BuildRequest(product=PRODUCT, seed=23)
    doc = build_document(req)
    assert doc.fingerprint() == build_document(req).fingerprint()
    assert doc.fingerprint() != build_document(replace(req, seed=24)).fingerprint()
    brace = next(p for p in doc.placements if p.role == 'brace')
    others = [p for p in doc.placements if p.id != brace.id]
    for parts in (others, others+[replace(brace, position=(0, 1, 0))]):
        check = next(rule_checks(replace(doc, placements=parts), None))
        assert not check[1] and check[-1] == [brace.id]
