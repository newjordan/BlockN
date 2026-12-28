import pytest
from core.architecture.cathedral import Cathedral, BuildRequest
from core.architecture.westwork import Bounds, faults, intact


@pytest.fixture(scope='module')
def choir():
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept',
                               parameters={'westwork':True,'openwork':True}))
    c.compose()
    return c


def test_narthex(choir):
    parts = choir.placements
    assert len(parts)>10000 and intact(parts)
    for key,value in [('narthex',(5,9)),('effigy',13)]:
        assert not intact([p for p in parts if p.parameters.get(key)!=value])


def test_tribunes(choir):
    parts,z = choir.placements,choir.front
    boxes = list(map(Bounds.of,parts))
    assert not list(faults(boxes,z))
    for s in (-1,1):
        assert next(faults([b for b,p in zip(boxes,parts) if p.parameters.get('tribune')!=(s,10)],z))
        for x,y,d in [(1.55,1,4),(4,5,1),(1.4,6,3)]:
            assert next(faults(boxes+[Bounds((s*x,y,z+d),(s*x+.1,y+.1,z+d+.1))],z))
