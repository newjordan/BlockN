from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request
from core.architecture.service import author_document
from core.architecture.shaker import (ENTRY_HEIGHT, ENTRY_WIDTH, PRODUCT, PROFILES,
                                      SIZE, VARIANTS, Meetinghouse, rule_checks)


@pytest.mark.parametrize('w,h,d,roof', list(product(*SIZE.values(), PROFILES)))
def test_envelope_corners(w, h, d, roof):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=63,
                       parameters={'roof': roof})
    doc = author_document(req)
    assert all(c[1] for c in rule_checks(doc, None))
    _, _, eave, shoulder, knee, centers = Meetinghouse(doc.request).layout()
    assert (shoulder-eave)/(d/2-knee) > (h-shoulder)/knee
    assert centers == pytest.approx([-c for c in reversed(centers)])
    steps = [p for p in doc.placements if p.role == 'step']
    assert len(steps) == 4
    assert all(p.dimensions[0] == pytest.approx(ENTRY_WIDTH+.26) for p in steps)


@pytest.mark.parametrize('roof,variant', list(product(PROFILES, VARIANTS)))
def test_compile(roof, variant):
    result = build(BuildRequest(product=PRODUCT, variant=variant, parameters={'roof': roof}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']


def test_catalog_seed_bays_and_damage_detection():
    assert describe_product(PRODUCT)['architect_id'] == 'shaker'
    req = roll_request(PRODUCT, 44)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert Meetinghouse(req).layout()[4] != Meetinghouse(replace(req, seed=45)).layout()[4]
    narrow, wide = [author_document(replace(req, width=w)) for w in SIZE['width']]
    assert sum(p.role == 'glass' for p in wide.placements) > sum(p.role == 'glass' for p in narrow.placements)
    _, z, _, _, _, centers = Meetinghouse(doc.request).layout()
    siding = next(p for p in doc.placements if p.role == 'clapboard')
    obstruction = replace(siding, position=(centers[0], ENTRY_HEIGHT/2, -z))
    damaged = replace(doc, placements=[p for p in doc.placements
                     if p.role != 'shingle' or p.parameters['band'] != 0] + [obstruction])
    assert {c[0] for c in rule_checks(damaged, None) if not c[1]} == {
        'shaker_clear_paired_entries', 'shaker_four_roof_planes'}
