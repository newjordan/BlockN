from dataclasses import replace
from itertools import product

import pytest

from core.architecture.bandeirista import PORCHES, PRODUCT, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.masonry import ashlar_checks
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def make(porch, finish, size=(12, 5.4, 8), seed=41):
    doc = author_document(BuildRequest(product=PRODUCT, variant=finish, width=size[0],
                                       height=size[1], depth=size[2], seed=seed,
                                       parameters={'porch': porch}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc)+ashlar_checks(doc) if c.status != 'pass']
    return doc


@pytest.mark.parametrize('porch,finish', list(product(PORCHES, VARIANTS)))
def test_porch_is_independent_of_finish(porch, finish):
    parts = make(porch, finish).placements
    assert any(p.role == 'baluster' for p in parts) == (porch == PORCHES[1])
    assert len({p.parameters['slope'] for p in parts if p.role == 'tile'}) == 4
    feet = [p for p in parts if p.parameters.get('face') == 'porch-back' and
            p.position[1]-p.dimensions[1]/2 < .29]
    assert min(abs(p.position[0])-p.dimensions[0]/2 for p in feet) == pytest.approx(.60)


def test_growth_and_seed():
    small = make(PORCHES[0], VARIANTS[0], (10, 5, 6))
    large = make(PORCHES[1], VARIANTS[1], (18, 7, 9))
    for role in ('tile', 'shutter', 'earth'):
        assert sum(p.role == role for p in large.placements) > sum(p.role == role for p in small.placements)
    request = roll_request(PRODUCT, 19)
    assert request == roll_request(PRODUCT, 19)
    changed = make(PORCHES[0], VARIANTS[0], (18, 7, 9), seed=request.seed)
    assert min(p.position[1] for p in large.placements if p.role == 'tile') != min(
        p.position[1] for p in changed.placements if p.role == 'tile')


def test_blocked_alpendre_is_detected():
    doc = make(PORCHES[1], VARIANTS[0])
    post = next(p for p in doc.placements if p.role == 'post')
    doc.placements[doc.placements.index(post)] = replace(post, position=(0, *post.position[1:]))
    assert next(c for c in historic_checks(doc) if c.code == 'bandeirista.porch_access').status == 'fail'
