from dataclasses import replace
from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document
from core.architecture.woolshed import ENTRY, FLOOR, HEAD, MONITORS, PRODUCT, VARIANTS


@pytest.mark.parametrize('monitor,variant', list(product(MONITORS, VARIANTS)))
def test_styles(monitor, variant):
    doc = author_document(BuildRequest(product=PRODUCT, seed=41, variant=variant,
                                       parameters={'monitor': monitor}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((10., 6.4, 18.))
    roles = {p.role for p in doc.placements}
    assert roles & {'glass', 'louvre'} == ({'glass'} if monitor == 'glazed' else {'louvre'})
    assert not [c for c in historic_checks(doc) if c.status != 'pass']


def test_bays_grow_without_stretching_the_loading_entry():
    req = roll_request(PRODUCT, 7)
    assert req == roll_request(PRODUCT, 7)
    counts = []
    for w, h, d in ((8., 5.5, 10.), (14., 8., 30.)):
        doc = author_document(replace(req, width=w, height=h, depth=d))
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx((w, h, d))
        assert not [c for c in historic_checks(doc) if c.status != 'pass']
        front = [p for p in doc.placements if p.role == 'board' and p.position[2] == -d/2+.42
                 and FLOOR < p.position[1] < FLOOR+HEAD]
        assert min(abs(p.position[0])-p.dimensions[0]/2 for p in front) == pytest.approx(ENTRY/2)
        counts.append(doc.metadata['woolshed_rules']['bays'])
    assert counts[1] > counts[0]
