import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document
from core.architecture.sugarshack import DOOR, FLOOR, HEAD, PRODUCT, VARIANTS, VENTS


def build(size, vent, variant=VARIANTS[0], seed=41):
    w, h, d = size
    result = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                           variant=variant, seed=seed, parameters={'vent': vent}))
    a, b = extent(result.placements)
    assert b-a == pytest.approx(size)
    assert not [check.code for check in historic_checks(result) if check.status != 'pass']
    return result.placements


@pytest.mark.parametrize('finish', VARIANTS)
@pytest.mark.parametrize('vent', VENTS)
def test_monitor_and_open_front_door(vent, finish):
    parts = build((6, 5.2, 10), vent, finish)
    assert any(p.role == 'louver' for p in parts) == (vent == VENTS[1])
    assert {p.parameters['face'] for p in parts if p.role == 'sheet'} == {'main', 'hood'}
    assert not [p.id for p in parts if abs(p.position[2]+4.7) < .1
                and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7
                and p.position[1]+p.dimensions[1]/2 > FLOOR+1e-7
                and p.position[1]-p.dimensions[1]/2 < HEAD-1e-7]


def test_growth_and_seed():
    small = build((5, 4.8, 7), VENTS[1])
    large = build((8, 6.2, 15), VENTS[1])
    rerolled = build((5, 4.8, 7), VENTS[1], seed=7)
    for role in ('glass', 'sheet', 'siding', 'frame'):
        assert sum(p.role == role for p in large) > sum(p.role == role for p in small)
    assert [p.position for p in small if p.role == 'sheet'] != [p.position for p in rerolled if p.role == 'sheet']
    request = roll_request(PRODUCT, 19)
    assert request == roll_request(PRODUCT, 19)
    assert all(c.status == 'pass' for c in historic_checks(author_document(request)))
