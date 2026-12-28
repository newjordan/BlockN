from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from core.architecture import BuildRequest, describe_product
from core.architecture.puebloterrace import PRODUCT, PROFILES, SIZE, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', tuple(product(*SIZE.values(), PROFILES)))
def test_terrace_geometry(w, h, d, profile):
    doc = build_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                      seed=23, parameters={'terrace': profile}))
    centers = np.array([p.position for p in doc.placements])
    half = np.array([p.dimensions for p in doc.placements])/2
    lo, hi = centers-half, centers+half
    assert hi.max(axis=0)-lo.min(axis=0) == pytest.approx((w,h,d), abs=1e-5)
    rules = doc.metadata['puebloterrace_rules']
    step, y = rules['bearing_wall'], rules['terrace_level']
    assert rules['terrace'] == profile
    assert rules['terrace_depth']/(d-.72) == pytest.approx(.42 if profile == 'compact' else .55, rel=.046)
    for base, start in ((.16, -d/2+.72), (y, step)):
        assert not np.any(np.all((lo < (.42, base+1.87, start+.44-1e-6)) &
                                 (hi > (-.42, base+.01, start+1e-6)), axis=1))
    rung_heights = [p.position[1] for p in doc.placements if p.parameters.get('part') == 'rung']
    assert rung_heights[-1] == pytest.approx(y)
    assert max(np.diff([.16]+rung_heights)) <= .29


def test_seed_and_damage():
    req = BuildRequest(product=PRODUCT, seed=23)
    doc = build_document(req)
    assert describe_product(PRODUCT)['architect_id'] == 'puebloterrace'
    assert doc.placements == build_document(req).placements
    assert doc.placements != build_document(replace(req, seed=24)).placements
    beam = next(p for p in doc.placements if p.role == 'viga')
    pieces = [p for p in doc.placements if p != beam]
    for altered in (pieces, pieces+[replace(beam, position=(0,1,0))]):
        check = next(rule_checks(replace(doc, placements=altered), None))
        assert not check[1] and check[-1] == [beam.id]
