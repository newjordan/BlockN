import pytest
from core.architecture import BuildRequest
from core.architecture.cathedral import Cathedral
from core.architecture.cloister import vaulted_garth
from core.architecture.grammar import Bounds, paved_below


def circuit(boxes, aisle=False):
    z = -9.3648
    x = 16.1184
    runs = [(x-.7, x+.7, z-6.7, z+6.7), (x+11.3,x+12.7,z-6.7,z+6.7),
            (x-.7,x+12.7,z-6.7,z-5.3), (x-.7,x+12.7,z+5.3,z+6.7)]
    if aisle:
        runs.append((8,x,z-.7,z+.7))
    for a,b,c,d in runs:
        route = Bounds((a,.45,c),(b,2.55,d))
        if not paved_below(route,boxes) or any(route.intersects(s) for s in boxes):
            return False
    return True


def test_walk_damage():
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'cloister':True}))
    vaulted_garth(c,-9.3648,3.1392)
    assert len({p.parameters['cell'] for p in c.placements if p.role=='cloister_web' and p.parameters['unit']=='web'}) == 16
    boxes = [Bounds(tuple(x-y/2 for x,y in zip(p.position,p.dimensions)),
                    tuple(x+y/2 for x,y in zip(p.position,p.dimensions))) for p in c.placements]
    assert circuit(boxes)
    assert not circuit([b for b in boxes if not (b.low[0]<16.1<b.high[0] and b.high[1]<.46)])
    assert not circuit(boxes+[Bounds((27,.45,-10),(29,2,-9))])


def test_exported_aisle_and_complete_circuit():
    from scripts.cathedral_plates import OUT, geometry
    path = OUT/'garth.glb'
    if not path.exists():
        pytest.skip('generate with python -m scripts.garth_plates')
    boxes = [Bounds(*b) for b in geometry(path)[2] if b[0][1]<2.55]
    assert circuit(boxes, True)
    assert not circuit(boxes+[Bounds((10,.45,-10),(11,3,-9))],True)


def test_chapter_bearings_and_passage():
    from dataclasses import replace
    from scripts.chapter_plates import passage, Z, EDGE
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'cloister':True}))
    vaulted_garth(c,Z,3.1392)

    def box(p):
        return Bounds(tuple(x-y/2 for x,y in zip(p.position,p.dimensions)),
                      tuple(x+y/2 for x,y in zip(p.position,p.dimensions)))

    boxes = [box(p) for p in c.placements]
    assert passage(boxes)
    assert not passage(boxes+[Bounds((EDGE,.45,Z-.5),(EDGE+.4,2,Z+.5))])
    assert not passage([b for b in boxes if b.low[0]<EDGE or b.high[1]>.46])
    heels = [p for p in c.placements if p.parameters.get('unit')=='fan' and p.parameters['ring']==0]
    caps = [p for p in c.placements if 'chapter_station' in p.parameters and box(p).low[1]>4.3]
    assert len(heels)==64 and len(caps)==6

    def seated(stones):
        return all(any(abs(box(h).low[1]-box(s).high[1])<1e-6 and all(
            box(s).low[i]<=box(h).low[i]<=box(h).high[i]<=box(s).high[i] for i in (0,2))
            for s in stones) for h in heels)

    assert seated(caps)
    assert not seated(caps[1:])
    x,y,z = caps[0].position
    assert not seated([replace(caps[0],position=(x+1,y,z)),*caps[1:]])
