from dataclasses import replace
from itertools import product
from math import ceil

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.maru import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_maru_envelope(w, h, d, profile):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                       variant=VARIANTS[PROFILES.index(profile)], parameters={'eave-profile': profile})
    result = build(req)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    doc = result.document
    rules = doc.metadata['maru_rules']
    assert rules['clear_height'] >= 2
    posts = [p for p in doc.placements if p.role == 'post']
    assert len(posts) == 2*(1+ceil((w-1.2)/2.95))
    assert all(abs(p.position[2]) == pytest.approx(rules['post_row_half_span']) for p in posts)
    assert {p.substance for p in doc.placements} == {'softwood', 'granite', 'clay-roof-tile'}
    slopes = [(v-u)/(a-b) for a,b,u,v in zip(rules['roof_stations'], rules['roof_stations'][1:],
                                            rules['roof_levels'], rules['roof_levels'][1:])]
    assert 0 < slopes[0] < slopes[1] < slopes[2]


def test_catalog_replay_and_removed_bracket():
    req = BuildRequest(product=PRODUCT, seed=23)
    doc = build_document(req)
    assert describe_product(PRODUCT)['architect_id'] == 'maru'
    assert doc.fingerprint() == build_document(req).fingerprint()
    assert doc.fingerprint() != build_document(replace(req, seed=24)).fingerprint()
    bracket = next(p for p in doc.placements if p.role == 'bracket')
    rest = [p for p in doc.placements if p != bracket]
    for parts in (rest, rest+[replace(bracket, position=(0, 0, 0))]):
        check = next(rule_checks(replace(doc, placements=parts), None))
        assert not check[1] and check[-1] == [bracket.id]
