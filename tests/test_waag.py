from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document
from core.architecture.waag import CANOPIES, DOOR, FLOOR, HEAD, PRODUCT, VARIANTS


def build(size, canopy, variant=VARIANTS[0], seed=41):
    doc = author_document(BuildRequest(product=PRODUCT, width=size[0], height=size[1],
                                       depth=size[2], variant=variant, seed=seed,
                                       parameters={'canopy': canopy}))
    low, high = extent(doc.placements)
    assert high-low == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc.placements


@pytest.mark.parametrize('canopy,variant', list(product(CANOPIES, VARIANTS)))
def test_canopy_and_finish(canopy, variant):
    parts = build((7, 8, 11), canopy, variant)
    lintel = next(p for p in parts if p.role == 'lintel')
    assert lintel.dimensions[0] == pytest.approx(DOOR)
    assert lintel.position[1]-lintel.dimensions[1]/2 == pytest.approx(FLOOR+.025+HEAD)
    assert sum(p.role == 'post' for p in parts) == (2 if canopy == 'posted' else 0)
    assert sum(p.role == 'brace' for p in parts) == 2
    assert len({p.position[1] for p in parts if p.role == 'coping'}) >= 5


def test_growth_and_randomization():
    small = build((5.6, 7, 8), 'bracketed')
    large = build((10, 10, 17), 'bracketed')
    for role in ('brick', 'rafter', 'pane', 'tile'):
        assert sum(p.role == role for p in large) > sum(p.role == role for p in small)
    assert small != build((5.6, 7, 8), 'bracketed', seed=9)
    request = roll_request(PRODUCT, 23)
    assert request == roll_request(PRODUCT, 23)
    assert author_document(request).placements == author_document(request).placements
