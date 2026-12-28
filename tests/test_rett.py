from dataclasses import replace
from math import atan2, hypot, pi, sin

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request
from core.architecture.rett import PEN_MOUTH, PRODUCT, PROFILES, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('profile,pens', list(zip(PROFILES, (7, 11))))
@pytest.mark.parametrize('finish,substance', list(zip(VARIANTS, ('basalt', 'tuff'))))
def test_plan_and_finish(profile, pens, finish, substance):
    result = build(BuildRequest(product=PRODUCT, seed=41, variant=finish,
                                parameters={'pen-layout': profile}))
    doc = result.document
    assert result.quality.status == 'pass'
    assert result.quality.metrics['bounds_size'] == pytest.approx((20, 1.45, 20))
    assert doc.metadata['rett_rules']['pens'] == pens
    assert {p.substance for p in doc.placements} == {substance}
    # Check actual ground-course vertices: both edges of every narrow mouth
    # end at the fixed gap, and the entry lane has a wider inner opening.
    step = 2*pi/(pens+1)
    edges = [[] for _ in range(pens+1)]
    for p in doc.placements:
        if p.role == 'sorting_ring' and p.parameters['course'] == 0:
            k = p.parameters['sector']
            for vertex in p.parameters['vertices']:
                x, y, z = (c+d*v for c, d, v in zip(p.position, p.dimensions, vertex))
                if abs(y) < 1e-6 and hypot(x, z) == pytest.approx(6.):
                    theta = atan2(z, x) % (2*pi)
                    delta = (theta - (k+.5)*step + pi) % (2*pi) - pi
                    edges[k].append(abs(delta))
    assert [12*sin(min(side)) for side in edges] == pytest.approx([1.6]+[PEN_MOUTH]*pens)


def test_growth_replay_and_missing_stone():
    assert describe_product(PRODUCT)['architect_id'] == 'rett'
    req = BuildRequest(product=PRODUCT, width=14, depth=16, height=1.15, seed=41,
                       parameters={'pen-layout': PROFILES[0]})
    small = build_document(req)
    assert small.fingerprint() == build_document(req).fingerprint()
    assert small.fingerprint() != build_document(replace(req, seed=102)).fingerprint()
    large = build(replace(req, width=30, depth=25, height=1.8))
    assert large.quality.status == 'pass'
    assert large.quality.metrics['bounds_size'] == pytest.approx((30, 1.8, 25))
    assert large.document.metadata['rett_rules']['pens'] > small.metadata['rett_rules']['pens']
    altered = replace(small, placements=small.placements[1:])
    check = next(rule_checks(altered, None))
    assert not check[1] and check[-1] == [small.placements[0].id]
    rolled = roll_request(PRODUCT, 31)
    assert rolled == roll_request(PRODUCT, 31)
    assert build(rolled).quality.status == 'pass'
