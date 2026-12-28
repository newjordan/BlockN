from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.smokesauna import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_sauna_envelope(w, h, d, profile):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                       variant=VARIANTS[PROFILES.index(profile)], parameters={'roof-profile': profile})
    result = build(req)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    doc = result.document
    rules = doc.metadata["smokesauna_rules"]
    assert rules["course_height"] <= .22
    assert rules["door_head"] - .30 >= 1.85
    assert rules["door_width"] > .8
    assert {p.substance for p in doc.placements} == {"softwood", "granite"}


def test_catalog_replay_and_removed_log():
    req = BuildRequest(product=PRODUCT, seed=23)
    doc = build_document(req)
    assert describe_product(PRODUCT)['architect_id'] == 'smokesauna'
    assert doc.fingerprint() == build_document(req).fingerprint()
    assert doc.fingerprint() != build_document(replace(req, seed=24)).fingerprint()
    log = next(p for p in doc.placements if p.role == 'log')
    rest = [p for p in doc.placements if p != log]
    for parts in (rest, rest+[replace(log, position=(0, 0, 0))]):
        check = next(rule_checks(replace(doc, placements=parts), None))
        assert not check[1] and check[-1] == [log.id]
