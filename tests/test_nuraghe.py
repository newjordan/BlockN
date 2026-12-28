from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.nuraghe import DOOR_HEAD, PLINTH, PRODUCT, PROFILES, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('diameter,height,chamber,variant',
                         list(product((8, 12), (6, 10), PROFILES, VARIANTS)))
def test_envelope_and_clear_chamber(diameter, height, chamber, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=diameter, depth=diameter,
                                       height=height, seed=61, variant=variant,
                                       parameters={'chamber': chamber}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((diameter, height, diameter))
    assert {p.substance for p in doc.placements} == {variant.split('-')[1]}
    aperture = np.arcsin(.49/(diameter*.255))
    for p in doc.placements:
        if p.role != 'drum':
            continue
        vertices = np.asarray(p.parameters['vertices'])*p.dimensions+p.position
        if vertices[:, 1].max() <= PLINTH+1e-7 or vertices[:, 1].min() >= DOOR_HEAD-1e-7:
            continue
        angles = np.arctan2(vertices[:, 0], -vertices[:, 2])
        assert np.all(angles >= aperture-1e-7) or np.all(angles <= -aperture+1e-7) or np.all(vertices[:, 2] > 0)
    assert next(rule_checks(doc, None))[1]


def test_seeded_catalog_and_corbel_audit():
    req = roll_request(PRODUCT, 61)
    assert 8 <= req.width == req.depth <= 12
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert doc.placements != author_document(replace(req, seed=62)).placements
    flat = replace(doc, placements=[p for p in doc.placements if p.role != 'corbel'])
    assert not next(rule_checks(flat, None))[1]
