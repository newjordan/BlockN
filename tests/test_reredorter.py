import pytest
from core.architecture.reredorter import Bounds, build_document, intact, faults


@pytest.fixture(scope='module')
def parts():
    return build_document().placements


def test_vaults_and_seats(parts):
    assert len(parts) >= 10000 and intact(parts)
    for tag in ('barrel','seat'):
        i = next(i for i,p in enumerate(parts) if tag in p.parameters
                 and (tag == 'seat' or p.parameters.get('keystone')))
        assert not intact(parts[:i]+parts[i+1:])


def test_rainwright_circulation(parts):
    boxes = list(map(Bounds.of,parts))
    assert not list(faults(boxes))
    i = next(i for i,p in enumerate(parts) if p.parameters.get('rise') == (2,14))
    assert next(faults(boxes[:i]+boxes[i+1:]))
    for x,y,z in [(20,-2,7.3),(-7.5,1,3),(0,7,1),(16,10,7.3),(-5,3,7.3),(-1,0,7.3)]:
        assert next(faults(boxes+[Bounds((x,y,z),(x+.15,y+.15,z+.15))]))
