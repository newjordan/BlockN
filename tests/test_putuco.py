from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.putuco import PRODUCT, PROFILES, SIZE, VARIANTS, Putuco, build_document, rule_checks


@pytest.mark.parametrize('crown,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_size_limits(crown, variant, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, variant=variant,
                       parameters={'crown': crown}, seed=71)
    doc = build_document(req)
    low, high = extent(doc.placements)
    assert low == pytest.approx((-w/2, 0., -d/2), abs=1e-6)
    assert high == pytest.approx((w/2, h, d/2))
    assert all(c[1] for c in rule_checks(doc, None))
    rings = [r for r in Putuco(req).rings() if r[0] == 'corbel']
    for prev, curr in zip(rings, rings[1:]):
        for axis in (2, 3):
            assert 0 < prev[axis]-curr[axis] <= .135001
    assert all(max(p.dimensions) <= .481 for p in doc.placements if p.role != 'lintel')


def test_growth_seed_and_damage():
    req = BuildRequest(product=PRODUCT, width=3., seed=71, parameters={'crown': PROFILES[1]})
    doc = build_document(req)
    assert build_document(req).fingerprint() == doc.fingerprint()
    assert list(Putuco(req).rings()) != list(Putuco(replace(req, seed=2)).rings())
    assert len(build_document(replace(req, width=5.)).placements) > len(doc.placements)
    assert all(c[1] for c in rule_checks(build_document(roll_request(PRODUCT, 13)), None))
    unit = next(p for p in doc.placements if p.role == 'corbel')
    blocked = replace(unit, id='blockage', position=(0., .8, -2.), role='wall')
    damaged = replace(doc, placements=[p for p in doc.placements if p != unit]+[blocked])
    assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == [
        'closed_corbel_crown', 'clear_low_entrance']
