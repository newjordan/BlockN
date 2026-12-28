from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from core.architecture import BuildRequest, describe_product
from core.architecture.kallanka import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_hall_envelope_and_passages(w, h, d, profile):
    doc = build_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                      seed=23, parameters={'wall-batter': profile}))
    centers = np.array([p.position for p in doc.placements])
    half = np.array([p.dimensions for p in doc.placements])/2
    lo, hi = centers-half, centers+half
    assert hi.max(axis=0)-lo.min(axis=0) == pytest.approx((w,h,d), abs=1e-6)
    rules = doc.metadata['kallanka_rules']
    assert rules['wall_batter'] == (.052 if profile == PROFILES[0] else .103)
    doors = rules['door_centers']
    assert len(doors) == (3 if d == 12 else 6)
    lintels = [p for p in doc.placements if p.role == 'lintel']
    assert len(lintels) == len(doors)
    for center, beam in zip(doors, lintels):
        assert beam.position[2] == pytest.approx(center)
        assert beam.position[1]-beam.dimensions[1]/2 == pytest.approx(2.10)
        assert not np.any(np.all((lo < (0,2.099,center+.43)) &
                                 (hi > (-w/2,.001,center-.43)), axis=1))
    assert len([p for p in doc.placements if p.role == 'rafter']) == 2*rules['frame_count']
    assert not np.any(np.all((lo < (.70,2.35,d/2-1.12)) & (hi > (-.70,.01,1.12-d/2)), axis=1))


def test_catalog_seed_finish_and_damage():
    req = BuildRequest(product=PRODUCT, seed=23)
    doc = build_document(req)
    assert describe_product(PRODUCT)['architect_id'] == 'kallanka'
    assert doc.placements == build_document(doc.request).placements
    assert doc.placements != build_document(replace(doc.request, seed=24)).placements
    warm = build_document(replace(doc.request, variant=VARIANTS[1]))
    assert {p.substance for p in doc.placements if p.role == 'stone'} == {'granite'}
    assert {p.substance for p in warm.placements if p.role == 'stone'} == {'sandstone'}
    beam = next(p for p in doc.placements if p.role == 'lintel')
    remaining = [p for p in doc.placements if p != beam]
    for placements in (remaining, remaining+[replace(beam, position=(0,1,0))]):
        check = next(rule_checks(replace(doc, placements=placements), None))
        assert not check[1] and check[-1] == [beam.id]
