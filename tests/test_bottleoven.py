from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from core.architecture.bottleoven import BASE, DOOR_HEIGHT, DOOR_WIDTH, PRODUCT, PROFILES, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def points(p):
    return np.array(p.parameters['vertices'])*p.dimensions+p.position


@pytest.mark.parametrize('profile,variant', list(product(PROFILES, VARIANTS)))
def test_bottle_oven(profile, variant):
    doc = author_document(BuildRequest(product=PRODUCT, seed=41, variant=variant,
                                       parameters={'profile': profile}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((7., 12., 7.))
    assert doc.metadata['bottleoven_rules']['profile'] == profile
    assert not [c for c in historic_checks(doc) if c.status != 'pass']
    assert_shell_voids(doc)


def assert_shell_voids(doc):
    lo, hi = extent(doc.placements)
    width, _, depth = hi-lo
    stretch = depth/width
    for p in doc.placements:
        pts = points(p)
        if p.role == 'hovel' and pts[:, 1].max() <= BASE+DOOR_HEIGHT+1e-8:
            # No front masonry crosses the fixed horizontal interval of the entry.
            front = pts[pts[:, 2] < -1e-8, 0]
            assert not len(front) or np.all(np.abs(front) >= DOOR_WIDTH/2-1e-8)
        if p.role == 'rim':
            radius = np.hypot(pts[:, 0], pts[:, 2]/stretch)
            assert radius.min()*2 == pytest.approx(doc.metadata['bottleoven_rules']['throat_diameter'])
            assert radius.min() > 0


def test_bottle_oven_grows_by_courses_and_bricks():
    req = roll_request(PRODUCT, 37)
    assert req == roll_request(PRODUCT, 37)
    counts = []
    for w, h, d in ((5.4, 8., 5.2), (9.8, 17., 10.)):
        doc = author_document(replace(req, width=w, height=h, depth=d))
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx((w, h, d))
        assert_shell_voids(doc)
        counts.append((doc.metadata['bottleoven_rules']['courses'], len(doc.placements)))
    assert all(a < b for a, b in zip(*counts))
