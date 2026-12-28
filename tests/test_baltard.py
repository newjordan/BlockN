from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.baltard import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.service import author_document


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_open_iron_market(profile, variant, w, h, d):
    doc = author_document(BuildRequest(product=PRODUCT, seed=71, width=w, height=h, depth=d,
                                       variant=variant, parameters={'clerestory': profile}))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    frames = [p for p in doc.placements if p.role == 'rib' and p.parameters['span'] == 'nave']
    assert len({p.parameters['frame'] for p in frames}) == doc.metadata['baltard_rules']['bays']+1
    for i in range(doc.metadata['baltard_rules']['bays']+1):
        segments = [p for p in frames if p.parameters['frame'] == i]
        assert sum(p.dimensions[0] for p in segments) == pytest.approx(w*.58)
        for left, right in zip(segments, segments[1:]):
            assert left.position[0]+left.dimensions[0]/2 == pytest.approx(right.position[0]-right.dimensions[0]/2)
    assert not oversized(doc.placements)
    # No low member occupies the central pedestrian aisle.
    for p in doc.placements:
        x, y, _ = p.position
        dx, dy, _ = p.dimensions
        assert abs(x)-dx/2 >= w*.25 or y-dy/2 > 2.4
    assert {p.role for p in doc.placements} & {'glass','louver'} == {
        'glass' if profile == 'glazed' else 'louver'}
    assert all(check[1] for check in rule_checks(doc, None))


def test_seed_growth_and_missing_rib():
    req = roll_request(PRODUCT, 71)
    assert req == roll_request(PRODUCT, 71)
    short, long = [author_document(replace(req, depth=d)) for d in SIZE['depth']]
    assert short.metadata['baltard_rules']['bays'] < long.metadata['baltard_rules']['bays']
    rib = next(p for p in short.placements if p.role == 'rib')
    damaged = replace(short, placements=[p for p in short.placements if p.id != rib.id])
    assert [check[0] for check in rule_checks(damaged, None) if not check[1]] == ['complete_iron_frames']
