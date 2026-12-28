from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.ifugao import DOOR, PRODUCT, ROOFS, VARIANTS
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(roof, finish, size=(4.8, 6.2, 5.4), seed=41):
    doc = author_document(BuildRequest(product=PRODUCT, width=size[0], height=size[1],
                                       depth=size[2], seed=seed, variant=finish,
                                       parameters={'roof': roof}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [check.code for check in historic_checks(doc) if check.status != 'pass']
    return doc


@pytest.mark.parametrize('roof,finish', list(product(ROOFS, VARIANTS)))
def test_roofs_and_finishes_are_independent(roof, finish):
    doc = build(roof, finish)
    p = doc.placements
    assert sum(q.role == 'post' for q in p) == sum(q.role == 'guard' for q in p) == 4
    assert {q.parameters['slope'] for q in p if q.role == 'thatch'} == set(range(4))
    assert (max(q.position[2]+q.dimensions[2]/2 for q in p if q.role == 'crest') > .2) == (roof == ROOFS[1])
    assert max(q.material[0] for q in p if q.role == 'thatch') == (180 if finish == VARIANTS[0] else 148)


def test_growth_adds_members_but_preserves_four_posts_and_entry():
    small = build(ROOFS[1], VARIANTS[0], (3.8, 5.6, 4.2))
    large = build(ROOFS[1], VARIANTS[0], (6, 7.5, 6.8))
    for role in ('deck', 'joist', 'rafter', 'thatch'):
        assert sum(p.role == role for p in small.placements) < sum(p.role == role for p in large.placements)
    for doc in (small, large):
        assert sum(p.role == 'post' for p in doc.placements) == 4
        a, b = sorted((p for p in doc.placements if p.role == 'jamb'), key=lambda p: p.position[0])
        assert b.position[0]-a.position[0]-(a.dimensions[0]+b.dimensions[0])/2 == pytest.approx(DOOR[0])
        assert a.dimensions[1] == b.dimensions[1] == pytest.approx(DOOR[1])


def test_seeds_replay_and_vary_build_geometry():
    assert roll_request(PRODUCT, 7) == roll_request(PRODUCT, 7)
    def post_height(seed):
        return next(p.dimensions[1] for p in build(ROOFS[1], VARIANTS[1], seed=seed).placements if p.role == 'post')
    assert post_height(7) == post_height(7)
    assert post_height(7) != post_height(41)
