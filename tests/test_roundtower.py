from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from core.architecture import BuildRequest, describe_product
from core.architecture.historic import extent, roll_request
from core.architecture.roundtower import (
    PRODUCT, PROFILES, VARIANTS, RoundTower, build_document, rule_checks,
)


@pytest.mark.parametrize('diameter,height,profile', list(product((4, 6), (16, 28), PROFILES)))
def test_tower_envelope_and_openings(diameter, height, profile):
    req = BuildRequest(product=PRODUCT, width=diameter, height=height, depth=diameter,
                       parameters={'spire-profile': profile}, seed=23)
    doc = build_document(req)
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((diameter, height, diameter), abs=1e-6)
    radius, crown, eave, openings = RoundTower(req).layout()
    assert crown < radius
    assert (height-eave)/crown == pytest.approx(1.05 if profile == PROFILES[0] else 1.62)
    assert len(openings) == 5 and openings[0][2] > 2
    for p in doc.placements:
        if p.role not in ('ashlar', 'lintel'):
            continue
        vertices = np.asarray(p.parameters['vertices'])*p.dimensions+p.position
        for angle, half, sill, head in openings:
            if vertices[:, 1].min() >= head-1e-6 or vertices[:, 1].max() <= sill+1e-6:
                continue
            delta = np.arctan2(vertices[:, 2], vertices[:, 0])-angle
            wrapped = (delta+np.pi) % (2*np.pi)-np.pi
            assert np.all(np.abs(wrapped) >= half-1e-6)
            assert np.ptp(wrapped) > np.pi or wrapped.min()*wrapped.max() > 0
    assert next(rule_checks(doc, None))[1]


def test_catalog_reroll_material_and_damaged_lintel():
    assert describe_product(PRODUCT)['architect_id'] == 'roundtower'
    for seed in range(10):
        req = roll_request(PRODUCT, seed)
        assert 4 <= req.width == req.depth <= 6
    req = BuildRequest(product=PRODUCT, seed=23)
    doc = build_document(req)
    assert doc.placements == build_document(doc.request).placements
    assert doc.placements != build_document(replace(doc.request, seed=24)).placements
    warm = build_document(replace(doc.request, variant=VARIANTS[1]))
    assert {p.substance for p in warm.placements} == {'sandstone'}
    lintel = next(p for p in doc.placements if p.role == 'lintel')
    rest = [p for p in doc.placements if p != lintel]
    assert not next(rule_checks(replace(doc, placements=rest), None))[1]
    assert not next(rule_checks(replace(doc, placements=rest+[replace(lintel, position=(0, 0, 0))]), None))[1]
    with pytest.raises(ValueError, match='depth/width'):
        build_document(replace(doc.request, width=4, depth=6))
