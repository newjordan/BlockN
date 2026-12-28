from itertools import product

import pytest

from core.architecture.balagan import DOOR, FLOOR, HEAD, PRODUCT, VARIANTS, WINDOWS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(size, windows, variant, seed=41):
    doc = author_document(BuildRequest(product=PRODUCT, width=size[0], height=size[1],
                                       depth=size[2], variant=variant, seed=seed,
                                       parameters={'windows': windows}))
    low, high = extent(doc.placements)
    assert high-low == pytest.approx(size)
    assert not [check.code for check in historic_checks(doc) if check.status != 'pass']
    return doc.placements


@pytest.mark.parametrize('windows,variant', list(product(WINDOWS, VARIANTS)))
def test_style_and_finish(windows, variant):
    parts = build((5, 3.25, 7), windows, variant)
    assert sum(p.role == 'pane' for p in parts) == WINDOWS.index(windows)+1
    lintel = next(p for p in parts if p.role == 'lintel' and p.parameters['face'] == 'front')
    assert lintel.dimensions[0] == pytest.approx(DOOR)
    assert lintel.position[1]-lintel.dimensions[1]/2 == pytest.approx(FLOOR+HEAD)
    assert {p.parameters['face'] for p in parts if p.role == 'turf'} == {'hip', 'slope'}


def test_growth_and_seed():
    small = build((4, 3, 5), 'paired', VARIANTS[0])
    large = build((7, 4, 11), 'paired', VARIANTS[0])
    for role in ('log', 'tie', 'rafter', 'turf'):
        assert sum(p.role == role for p in large) > sum(p.role == role for p in small)
    assert small != build((4, 3, 5), 'paired', VARIANTS[0], seed=17)
    request = roll_request(PRODUCT, 29)
    assert request == roll_request(PRODUCT, 29)
    assert author_document(request).placements == author_document(request).placements
