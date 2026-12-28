from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.maramures import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.members import oversized
from core.architecture.service import author_document


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
@pytest.mark.parametrize('eaves,variant', list(product(PROFILES, VARIANTS)))
def test_supported_envelope(w, h, d, eaves, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=42,
                                       variant=variant, parameters={'eaves': eaves}))
    low, high = extent(doc.placements)
    assert low == pytest.approx((-w/2, 0, -d/2))
    assert high == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    center = doc.metadata['maramures_rules']['tower_center']
    shingles = [p for p in doc.placements if p.role == 'shingle']
    assert shingles and all(abs(p.position[0])-p.dimensions[0]/2 >= .83 or
                            abs(p.position[2]-center)-p.dimensions[2]/2 >= .83
                            for p in shingles)
    assert all(p.dimensions == pytest.approx((.025,.81,.48)) for p in doc.placements if p.role == 'glass')


def test_growth_seed_and_faults():
    req = replace(roll_request(PRODUCT, 19), width=6, height=14, depth=9)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    seeded = author_document(replace(req, seed=42))
    assert seeded.metadata['maramures_rules']['gallery_deck'] != doc.metadata['maramures_rules']['gallery_deck']
    longer = author_document(replace(req, depth=16))
    assert longer.metadata['maramures_rules']['window_bays'] > doc.metadata['maramures_rules']['window_bays']
    post = next(p for p in doc.placements if p.role == 'post')
    shaft = next(p for p in doc.placements if p.role == 'shaft')
    log = next(p for p in doc.placements if p.role == 'log' and p.parameters['face'] == 'front')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id not in {post.id, shaft.id, log.id}]
                      + [replace(shaft, position=(0, doc.metadata['maramures_rules']['gallery_deck']+.6,
                                                  doc.metadata['maramures_rules']['tower_center'])),
                         replace(log, position=(0, 1.2, log.position[2]))])
    assert {key for key, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'tower_posts', 'open_gallery', 'clear_west_door'}
    with pytest.raises(ValueError, match='depth'):
        author_document(replace(req, depth=17))
