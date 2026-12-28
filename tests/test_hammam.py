from itertools import product
from math import atan2, cos, hypot, sin

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from core.architecture.hammam import DOOR, LIGHTS, PRODUCT, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def bath(lights=None, finish=VARIANTS[0], seed=41, **size):
    return author_document(BuildRequest(product=PRODUCT, variant=finish, seed=seed,
                                       parameters={} if lights is None else {'dome-lights': lights}, **size))


def contains(p, point):
    local = (np.array(point)-p.position)/p.dimensions
    if np.any(abs(local) > .5+1e-8):
        return False
    if p.block_type == 'CUBE':
        return True
    planes = ConvexHull(p.parameters['vertices']).equations
    return np.all(planes[:, :3] @ local + planes[:, 3] <= 1e-8)


@pytest.mark.parametrize('lights,finish', list(product(LIGHTS, VARIANTS)))
def test_finishes_and_openings(lights, finish):
    doc = bath(lights, finish)
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((7, 7, 16))
    assert all(c.status == 'pass' for c in historic_checks(doc))
    walls = [p for p in doc.placements if p.role == 'wall']
    assert ((149, 118, 90, 255) in {p.material for p in walls}) == (finish == VARIANTS[1])
    for i, center in enumerate((0., .60, -.60)):
        section = [p for p in walls if p.parameters.get('section') == i]
        z = section[0].position[2]
        for sign in (-1, 1):
            assert not any(contains(p, (center+sign*(DOOR/2-.01), 1.1, z)) for p in section)
            assert any(contains(p, (center+sign*(DOOR/2+.01), 1.1, z)) for p in section)
    dome = [p for p in doc.placements if p.role == 'dome']
    slots = {}
    for p in dome:
        if p.parameters['skylight_jamb']:
            slots.setdefault(p.parameters['sector'], []).append(p)
    assert len(slots) == (4 if lights == LIGHTS[0] else 8)
    cz = next(p.position[2] for p in doc.placements if p.role == 'crown')
    for left, right in slots.values():
        angles = [atan2(p.position[2]-cz, p.position[0]) for p in (left, right)]
        angle = atan2(sum(map(sin, angles)), sum(map(cos, angles)))
        y = left.position[1]
        r = hypot(left.position[0], left.position[2]-cz)
        for radius in (r-.08, r, r+.08):
            assert not any(contains(p, (radius*cos(angle), y, cz+radius*sin(angle))) for p in dome)
        neighbor = next(p for p in dome if p.parameters['row'] == left.parameters['row']
                        and p.parameters['sector'] == left.parameters['sector']+1)
        assert contains(neighbor, neighbor.position)


def test_sizes_and_rolls():
    small = bath(seed=92, width=5, height=5.5, depth=12)
    large = bath(seed=92, width=10, height=10, depth=25)
    for doc, size in ((small, (5, 5.5, 12)), (large, (10, 10, 25))):
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size)
        assert all(c.status == 'pass' for c in historic_checks(doc))
    for role in ('barrel', 'dome'):
        assert sum(p.role == role for p in large.placements) > sum(p.role == role for p in small.placements)
    request = roll_request(PRODUCT, 92)
    assert request == roll_request(PRODUCT, 92)
    first = bath(seed=92)
    assert first.placements == bath(seed=92).placements
    assert next(p.position for p in first.placements if p.role == 'crown') != next(
        p.position for p in bath(seed=93).placements if p.role == 'crown')
