from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.bentar import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


@pytest.mark.parametrize('w,h,d,profile,variant', list(product(*SIZE.values(), PROFILES, VARIANTS)))
def test_envelope_and_rules(w, h, d, profile, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       variant=variant, seed=44, parameters={'silhouette': profile}))
    low, high = extent(doc.placements)
    assert low == pytest.approx((-w/2, 0, -d/2))
    assert high == pytest.approx((w/2, h, d/2))
    assert min(abs(p.position[0]) - p.dimensions[0]/2 for p in doc.placements) == pytest.approx(.9)
    assert all(check[1] for check in rule_checks(doc, None))
    assert {p.substance for p in doc.placements} == (
        {'basalt', 'fired-clay-brick'} if variant == VARIANTS[0] else {'basalt'})
    for side in (-1, 1):
        levels = {}
        for p in doc.placements:
            if p.role == 'cornice' and p.parameters['side'] == side:
                key = p.parameters['level']
                levels[key] = max(levels.get(key, 0), abs(p.position[0]) + p.dimensions[0]/2)
        edges = [levels[k] for k in sorted(levels)]
        assert len(edges) == (5 if profile == PROFILES[0] else 7)
        assert all(a > b for a, b in zip(edges, edges[1:]))


def test_seed_scaling_and_damage_detection():
    assert describe_product(PRODUCT)['architect_id'] == 'bentar'
    req = roll_request(PRODUCT, 62)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    other = author_document(replace(req, seed=63))
    assert [p.position for p in doc.placements] != [p.position for p in other.placements]
    narrow, wide = [author_document(replace(req, width=w)) for w in SIZE['width']]
    assert len(wide.placements) > len(narrow.placements)
    damaged = replace(doc, placements=[replace(doc.placements[0], position=(0, .1, 0)), *doc.placements[1:]])
    assert {c[0] for c in rule_checks(damaged, None) if not c[1]} == {
        'bentar_open_passage', 'bentar_mirrored_wings'}


@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
def test_compiles(profile, variant):
    result = build(BuildRequest(product=PRODUCT, variant=variant, parameters={'silhouette': profile}))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
