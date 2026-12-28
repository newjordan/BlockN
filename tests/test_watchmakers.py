import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document
from core.architecture.watchmakers import DOOR, HEAD, PRODUCT, SILL, VARIANTS, WORKSHOPS, bays


def build(size, mode, finish=VARIANTS[0], seed=41):
    w, h, d = size
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       seed=seed, variant=finish, parameters={'workshop': mode}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc.placements


@pytest.mark.parametrize('finish', VARIANTS)
@pytest.mark.parametrize('mode', WORKSHOPS)
def test_workshop_lights_and_clear_entrance(mode, finish):
    parts = build((10, 9, 8), mode, finish)
    lights = [p for p in parts if p.parameters.get('use') == 'workshop']
    assert len(lights) == bays(10)*(2+WORKSHOPS.index(mode))
    assert all(p.dimensions[:2] == pytest.approx((.448, HEAD-SILL-.052)) for p in lights)
    assert {p.substance for p in parts if p.role == 'tile'} == {
        'terracotta' if finish == VARIANTS[0] else 'slate'}
    assert not [p.id for p in parts if abs(p.position[2]+3.66) < .24
                and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7
                and p.position[1]+p.dimensions[1]/2 > .06+1e-7
                and p.position[1]-p.dimensions[1]/2 < 2.22-1e-7]


def test_growth_and_seed():
    small = build((7, 8.3, 6), WORKSHOPS[1])
    large = build((17, 10, 11), WORKSHOPS[1])
    rerolled = build((17, 10, 11), WORKSHOPS[1], seed=7)
    for role in ('tile', 'glass', 'bench', 'plaster'):
        assert sum(p.role == role for p in large) > sum(p.role == role for p in small)
    assert [p.position for p in large if p.role == 'rafter'] != [p.position for p in rerolled if p.role == 'rafter']
    request = roll_request(PRODUCT, 19)
    assert request == roll_request(PRODUCT, 19)
    assert all(c.status == 'pass' for c in historic_checks(author_document(request)))
