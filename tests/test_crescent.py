from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from core.architecture import BuildRequest
from core.architecture.crescent import ORDERS, PRODUCT, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.service import author_document


@pytest.mark.parametrize('order,variant', list(product(ORDERS, VARIANTS)))
def test_georgian_crescent(order, variant):
    doc = author_document(BuildRequest(product=PRODUCT, seed=41, variant=variant,
                                       parameters={'order': order}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((42., 12., 16.))
    assert any(p.role == 'pilaster' for p in doc.placements) == (order == ORDERS[0])
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    assert not oversized(doc.placements)


def test_growth_and_lintel_geometry():
    req = roll_request(PRODUCT, 41)
    assert req == roll_request(PRODUCT, 41)
    counts = []
    for w, h, d in ((32., 10., 13.), (72., 16., 24.)):
        doc = author_document(replace(req, width=w, height=h, depth=d))
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx((w, h, d))
        rules = doc.metadata['crescent_rules']
        counts.append((rules['houses'], rules['storeys']))
        heads = [p for p in doc.placements if p.role == 'head'
                 and p.parameters['bay'] % 3 == 1 and abs(p.position[1]-2.375) < 1e-8]
        # The front and rear exterior entries each have a fixed 2.05 m clear height
        # over the plinth, and a 1.10 m arc opening plus 70 mm bearing per side.
        assert len(heads) == 2*rules['houses']
        for p in heads:
            pts = np.array(p.parameters['vertices'])*p.dimensions+p.position
            angles = np.arctan2(pts[:, 0], pts[:, 2])
            assert np.ptp(angles)*np.hypot(pts[:, 0], pts[:, 2]).min() == pytest.approx(1.24)
        assert not oversized(doc.placements)
    assert counts[0][0] < counts[1][0]
    assert counts[0][1] < counts[1][1]
