import pytest
from core.architecture.water_palace import build_document, Bounds, faults, intact


@pytest.fixture(scope='module')
def palace():
    return build_document().placements


def test_vaults(palace):
    assert len(palace)>10000 and intact(palace)
    assert not intact([p for p in palace if not (p.parameters.get('opening_id')=='barrel:5:9'
                                                and p.parameters.get('keystone'))])


def test_garden(palace):
    boxes = list(map(Bounds.of,palace))
    assert not list(faults(boxes))
    for side in (-1,1):
        assert next(faults([b for b,p in zip(boxes,palace) if p.parameters.get('rise')!=(side,18)]))
    for x,y,z in [(0,-.7,11),(4,-.7,-3.5),(1.4,1,-3),(2.5,1,11),(-10,4,1),(4.5,7,11)]:
        assert next(faults(boxes+[Bounds((x,y,z),(x+.1,y+.1,z+.1))]))
