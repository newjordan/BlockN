from dataclasses import replace
from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.masonry import ashlar_checks
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document
from core.architecture.yali import ORIELS, PRODUCT, VARIANTS


def make(mode, finish, size=(13, 7.8, 8), seed=41):
    doc = author_document(BuildRequest(product=PRODUCT, variant=finish, width=size[0],
                                       height=size[1], depth=size[2], seed=seed,
                                       parameters={'oriels': mode}))
    low, high = extent(doc.placements)
    assert high - low == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) + ashlar_checks(doc) if c.status != 'pass']
    return doc


@pytest.mark.parametrize('mode,finish', list(product(ORIELS, VARIANTS)))
def test_oriel_styles_cross_with_finishes(mode, finish):
    parts = make(mode, finish).placements
    returns = [p for p in parts if p.role == 'sash' and p.parameters.get('face') == 'return']
    assert len(returns) == (2 if mode == ORIELS[0] else 4)
    front = [p for p in parts if p.role == 'sash' and p.parameters.get('face') == -1
             and p.parameters.get('level') == 1]
    depths = sorted({round(p.position[2], 5) for p in front})
    assert depths[1] - depths[0] == pytest.approx(.63)
    entry_boards = [p for p in parts if p.role == 'board' and p.parameters.get('face') == -1
                    and p.position[1] < 2.52]
    assert min(abs(p.position[0])-p.dimensions[0]/2 for p in entry_boards) == pytest.approx(.58)


def test_growth_and_seed():
    small = make(ORIELS[0], VARIANTS[0], (10, 7, 9))
    large = make(ORIELS[0], VARIANTS[0], (20, 9, 6))
    shifted = make(ORIELS[0], VARIANTS[0], (20, 9, 6), seed=43)
    assert roll_request(PRODUCT, 43) == roll_request(PRODUCT, 43)
    for role in ('board', 'sash', 'tile'):
        assert sum(p.role == role for p in large.placements) > sum(p.role == role for p in small.placements)
    assert max(p.dimensions[0] for p in large.placements if p.role == 'board') < 2.65
    assert min(p.position[1] for p in large.placements if p.role == 'tile') != min(
        p.position[1] for p in shifted.placements if p.role == 'tile')


def test_flattened_oriel_fails_geometry_check():
    doc = make(ORIELS[0], VARIANTS[0])
    sash = next(p for p in doc.placements if p.role == 'sash' and p.dimensions[0] > 1.25)
    x, y, z = sash.position
    doc.placements[doc.placements.index(sash)] = replace(sash, position=(x, y, z+.63))
    assert next(c for c in historic_checks(doc) if c.code == 'yali.oriel_projection').status == 'fail'
