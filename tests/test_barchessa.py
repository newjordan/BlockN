from itertools import product

import pytest

from core.architecture.barchessa import ARCADES, PRODUCT, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(size, arcade, variant=VARIANTS[0], seed=41):
    doc = author_document(BuildRequest(product=PRODUCT, width=size[0], height=size[1],
                                       depth=size[2], variant=variant, seed=seed,
                                       parameters={'arcade': arcade}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc.placements


def arches(parts, face):
    return {p.parameters['opening_id'] for p in parts
            if p.role == 'voussoir' and p.parameters['face'] == face}


@pytest.mark.parametrize('arcade,variant', list(product(ARCADES, VARIANTS)))
def test_arcades_and_finishes(arcade, variant):
    parts = build((17, 6.5, 7), arcade, variant)
    assert len(arches(parts, 'front')) >= 4
    assert len(arches(parts, 'rear')) == (len(arches(parts, 'front')) if arcade == ARCADES[1] else 0)
    assert sum(p.parameters.get('keystone', False) for p in parts) == sum(
        len(arches(parts, side)) for side in ('front', 'rear'))


def test_growth_and_seed():
    small = build((10, 6, 5), ARCADES[1])
    large = build((28, 6, 10), ARCADES[1])
    assert len(arches(small, 'front')) < len(arches(large, 'front'))
    assert sum(p.role == 'tile' for p in small) < sum(p.role == 'tile' for p in large)
    assert small != build((10, 6, 5), ARCADES[1], seed=7)
    assert roll_request(PRODUCT, 7) == roll_request(PRODUCT, 7)
