from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.iglu import HANDS, HALF, PRODUCT, VARIANTS, rule_checks
from core.architecture.service import author_document


def solid_contains(placement, point):
    center, dims = np.array(placement.position), np.array(placement.dimensions)
    local = (np.array(point)-center)/dims
    if np.any(np.abs(local) > .5+1e-8):
        return False
    if placement.block_type == 'CUBE':
        return True
    equations = ConvexHull(placement.parameters['vertices']).equations
    return np.all(equations[:, :3] @ local + equations[:, 3] <= 1e-8)


@pytest.mark.parametrize('hand,finish', list(product(HANDS, VARIANTS)))
def test_shell_and_open_passage(hand, finish):
    doc = author_document(BuildRequest(product=PRODUCT, seed=41, variant=finish,
                                       parameters={'spiral': hand}))
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    lo, hi = extent(doc.placements)
    assert (lo[1], hi[1], hi[2]) == pytest.approx((0., 3., 3.25))
    assert {p.substance for p in doc.placements} == {'wind-packed-snow'}
    # Check the shell joint as well as the straight run of the crawl passage.
    for z, x in product(np.linspace(1.5, 3.25, 15), (-HALF+.02, 0., HALF-.02)):
        assert not any(solid_contains(p, (x, .55, z)) for p in doc.placements)
    assert not any(solid_contains(p, (0., 1.25, -.625)) for p in doc.placements)
    assert any(solid_contains(p, (0., 2.96, -.625)) for p in doc.placements)
    wedge = next(p for p in doc.placements if p.role == 'spiral_block')
    assert wedge.position[0] * (1 if hand == HANDS[0] else -1) > 0


def test_growth_and_reproducibility():
    req = roll_request(PRODUCT, 41)
    assert req == roll_request(PRODUCT, 41)
    req = replace(req, width=4., height=2., depth=5.)
    small = author_document(req)
    large = author_document(replace(req, width=8., height=4.5, depth=10.))
    assert len(large.placements) > len(small.placements)
    a, b = (doc.metadata['iglu_rules'] for doc in (small, large))
    assert a['spiral_turns'] < b['spiral_turns']
    assert a['entry_width_at_spring'] == b['entry_width_at_spring'] == 2*HALF
    remove = next(p.id for p in small.placements if p.role == 'crown_key')
    broken = replace(small, placements=[p for p in small.placements if p.id != remove])
    assert [key for key, ok, *_ in rule_checks(broken, None) if not ok] == ['keyed_spiral']
