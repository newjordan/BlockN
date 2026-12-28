from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document
from core.architecture.tukul import DOOR, PRODUCT, ROOFS, VARIANTS


def build(roof, finish, diameter=7, height=5.8, seed=41):
    request = BuildRequest(product=PRODUCT, width=diameter, height=height, depth=diameter,
                           seed=seed, variant=finish, parameters={'roof': roof})
    doc = author_document(request)
    low, high = extent(doc.placements)
    assert high-low == pytest.approx((diameter, height, diameter))
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc.placements


@pytest.mark.parametrize('roof,finish', list(product(ROOFS, VARIANTS)))
def test_roof_profile_and_finish(roof, finish):
    parts = build(roof, finish)
    rafters = [p for p in parts if p.role == 'rafter']
    assert len(rafters) == len({p.parameters['spoke'] for p in rafters})*(1+int(roof == ROOFS[1]))
    assert max(p.material[0] for p in parts if p.role == 'thatch') == (185 if finish == VARIANTS[0] else 159)


def test_envelope_growth_preserves_mast_and_door():
    small = build(ROOFS[1], VARIANTS[0], 5, 4.8)
    large = build(ROOFS[1], VARIANTS[0], 10, 8)
    for role in ('rafter', 'earth_course', 'thatch'):
        assert sum(p.role == role for p in large) > sum(p.role == role for p in small)
    for parts in (small, large):
        assert sum(p.role == 'mast' for p in parts) == 1
        a, b = sorted((p for p in parts if p.role == 'jamb'), key=lambda p: p.position[0])
        assert b.position[0]-a.position[0]-(a.dimensions[0]+b.dimensions[0])/2 == pytest.approx(DOOR[0])
        assert a.dimensions[1] == b.dimensions[1] == pytest.approx(DOOR[1])


def test_seeded_requests_replay_and_vary():
    assert roll_request(PRODUCT, 7) == roll_request(PRODUCT, 7)
    def rafter_height(seed):
        return next(p.position[1] for p in build(ROOFS[1], VARIANTS[0], seed=seed) if p.role == 'rafter')
    assert rafter_height(7) == rafter_height(7)
    assert rafter_height(7) != rafter_height(41)
