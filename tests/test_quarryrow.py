from itertools import product
from math import ceil

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.quarryrow import PRODUCT, STACKS, VARIANTS
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def make(style, finish, size, seed=41):
    doc = author_document(BuildRequest(product=PRODUCT, variant=finish, seed=seed,
                                       width=size[0], height=size[1], depth=size[2],
                                       parameters={'chimneys': style}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc


@pytest.mark.parametrize('style,finish', list(product(STACKS, VARIANTS)))
def test_cottage_styles_mix_with_finishes(style, finish):
    doc = make(style, finish, (14, 5.8, 5.8))
    stacks = {p.parameters['chimney'] for p in doc.placements if p.role == 'stack'}
    assert len(stacks) == (2 if style == STACKS[0] else 4)
    assert all((p.position[2] == 0) == (style == STACKS[0])
               for p in doc.placements if p.role == 'stack')
    assert {p.substance for p in doc.placements if p.role == 'slate'} == {'slate'}


def test_wider_rows_add_cottages_and_keep_lintels():
    for size, count in [((7, 6.5, 5), 2), ((17.5, 5.4, 7), 5), ((28, 5.4, 7), 8)]:
        doc = make(STACKS[0], VARIANTS[0], size, seed=23)
        doors = [p for p in doc.placements if p.role == 'lintel' and p.position[1] > 2.10]
        assert len(doors) == count
        assert [p.dimensions[0] for p in doors] == pytest.approx([.98]*count)
        assert len({p.parameters['chimney'] for p in doc.placements if p.role == 'stack'}) == ceil(count/2)
    assert roll_request(PRODUCT, 42) == roll_request(PRODUCT, 42)
