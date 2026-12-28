from dataclasses import replace
from itertools import product
from math import hypot

import pytest

from core.architecture import BuildRequest
from core.architecture.clickmill import PRODUCT, RUNNERS, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


def placements(doc, role):
    return [p for p in doc.placements if p.role == role]


@pytest.mark.parametrize('runner,variant,count', tuple(zip(RUNNERS, VARIANTS, (8, 12))))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_mill_envelope_and_drive_at_size_extremes(runner, variant, count, w, h, d):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                                       variant=variant, parameters={'runner': runner}))
    low, high = extent(doc.placements)
    assert low == pytest.approx((-w/2, 0, -d/2), abs=1e-6)
    assert high == pytest.approx((w/2, h, d/2), abs=1e-6)
    assert len(placements(doc, 'paddle')) == count
    for p in placements(doc, 'paddle'):
        x, y, z = p.position
        dx, dy, dz = p.dimensions
        radii = [hypot(x+dx*v[0], z+dz*v[2]) for v in p.parameters['vertices']]
        assert min(radii) < .185 and max(radii) < .95
        assert y+dy/2 < 1.18  # below the joists
    for p in placements(doc, 'floor') + placements(doc, 'joist'):
        x, _, z = p.position
        dx, _, dz = p.dimensions
        assert abs(x)-dx/2 >= .05 or abs(z)-dz/2 >= .05
    for p in placements(doc, 'wall') + placements(doc, 'lintel'):
        x, y, z = p.position
        dx, dy, dz = p.dimensions
        assert not (z < 0 and z-dz/2 < -d/2+.61999 and abs(x)-dx/2 < .40
                    and y-dy/2 < 3.21 and y+dy/2 > 1.41)
    for p in placements(doc, 'abutment'):
        assert abs(p.position[0])-p.dimensions[0]/2 > .99
    bottom = next(p for p in placements(doc, 'launder') if p.parameters['board'] == 0)
    x, y, z = bottom.position
    dx, dy, dz = bottom.dimensions
    vertices = [(x+dx*a, y+dy*b, z+dz*c) for a, b, c in bottom.parameters['vertices']]
    entry = min(v[1] for v in vertices if v[2] > d/2-.01)
    exit_y = min(v[1] for v in vertices if v[2] < .46)
    assert entry > exit_y
    assert hypot(.82, .45) < .94  # outlet center lies over the paddle sweep
    assert all(check[1] for check in rule_checks(doc, None))


def test_seed_growth_and_member_loss():
    req = roll_request(PRODUCT, 71)
    doc = author_document(req)
    assert author_document(roll_request(PRODUCT, 71)).fingerprint() == doc.fingerprint()
    seeded = author_document(replace(req, seed=72))
    assert placements(doc, 'slate')[0].parameters['vertices'] != placements(seeded, 'slate')[0].parameters['vertices']
    small = author_document(replace(req, depth=6))
    large = author_document(replace(req, depth=11))
    for role in ('slate', 'rafter', 'abutment'):
        assert len(placements(large, role)) > len(placements(small, role))
    for role, code in [('paddle', 'complete_direct_drive'), ('launder', 'complete_open_launder')]:
        missing = placements(doc, role)[0]
        damaged = replace(doc, placements=[p for p in doc.placements if p.id != missing.id])
        assert [check[0] for check in rule_checks(damaged, None) if not check[1]] == [code]
