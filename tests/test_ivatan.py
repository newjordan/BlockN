from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.ivatan import PRODUCT, VARIANTS, WINDOWS
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(size, windows, variant=VARIANTS[0], seed=41):
    doc = author_document(BuildRequest(product=PRODUCT, width=size[0], height=size[1],
                                       depth=size[2], variant=variant, seed=seed,
                                       parameters={'windows': windows}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc.placements


@pytest.mark.parametrize('windows,variant', list(product(WINDOWS, VARIANTS)))
def test_windows_and_finishes(windows, variant):
    parts = build((5.8, 4.8, 8.8), windows, variant)
    assert [p.parameters['face'] for p in parts if p.role == 'lintel'] == (
        ['front', 'rear'] if windows == WINDOWS[0] else ['front', 'right', 'right'])
    assert {p.parameters['slope'] for p in parts if p.role == 'cogon'} == set(range(4))
    assert all(p.dimensions[2] == pytest.approx(.62) for p in parts
               if p.role == 'rubble' and p.parameters['face'] == 'front')


def test_scaling_and_seed():
    small = build((4.8, 4.3, 7.2), WINDOWS[1])
    large = build((7.2, 6, 12), WINDOWS[1])
    for role in ('rubble', 'rafter', 'cogon'):
        assert sum(p.role == role for p in small) < sum(p.role == role for p in large)
    assert small != build((4.8, 4.3, 7.2), WINDOWS[1], seed=7)
    assert roll_request(PRODUCT, 7) == roll_request(PRODUCT, 7)
