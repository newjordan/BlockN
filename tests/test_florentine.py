from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.florentine import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_palazzo_envelope(w, h, d, profile):
    request = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                           variant=VARIANTS[PROFILES.index(profile)], parameters={'rustication': profile})
    doc = build_document(request)
    centers, half_sizes = (np.asarray([getattr(p, key) for p in doc.placements]) / scale
                           for key, scale in (('position', 1), ('dimensions', 2)))
    assert (centers+half_sizes).max(axis=0)-(centers-half_sizes).min(axis=0) == pytest.approx((w,h,d), abs=1e-5)
    rules = doc.metadata['florentine_rules']
    assert rules['rustication'] == profile
    assert rules['registers'] == 3
    assert rules['facade_bays'] == (3 if w == 10 else 7)
    bosses = [p for p in doc.placements if p.role == 'boss' and p.parameters['face'] == 'front']
    by_tier = {tier: [p for p in bosses if p.parameters['tier'] == tier] for tier in (0, 1)}
    assert by_tier[0] and by_tier[1]
    assert by_tier[0][0].dimensions[2] == pytest.approx(.115 if profile == PROFILES[1] else .065)
    assert by_tier[1][0].dimensions[2] == pytest.approx(.032)
    lo, hi = centers-half_sizes, centers+half_sizes
    # A 1 m wide × 2 m high door probe through the thickness of the front wall.
    probe_lo, probe_hi = (-.5,.161,-d/2), (.5,2.16,-d/2+.75)
    assert not np.any(np.all((lo < probe_hi) & (hi > probe_lo), axis=1))


def test_replay_catalog_quality_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23)
    result = build(request)
    doc = result.document
    assert result.quality.status == 'pass'
    assert describe_product(PRODUCT)['architect_id'] == 'florentine'
    assert doc.placements == build_document(doc.request).placements
    assert doc.placements != build_document(replace(doc.request, seed=24)).placements
    corbel = next(p for p in doc.placements if p.role == 'bracket')
    pieces = [p for p in doc.placements if p != corbel]
    for altered in (pieces, pieces+[replace(corbel, position=(0,1,0))]):
        check = next(rule_checks(replace(doc, placements=altered), None))
        assert not check[1] and check[-1] == [corbel.id]
