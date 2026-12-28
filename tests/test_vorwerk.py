from core.architecture import BuildRequest
from core.architecture.germancastles import SWABIA, build_document
from core.architecture.vorwerk import keyed, passage, Bounds


def test_bridgehead_damage():
    parts = build_document(BuildRequest(product=SWABIA, seed=41)).placements
    assert keyed(parts)
    for tag in ('span', 'vault'):
        lost = next(p for p in parts if p.parameters.get('crossing') == tag and p.parameters.get('keystone'))
        assert not keyed([p for p in parts if p is not lost])
    boxes = [Bounds.of(p) for p in parts]
    assert passage(boxes)
    assert not passage(boxes + [Bounds((14, 14, 33), (15, 17, 35))])
    assert not passage([b for p, b in zip(parts, boxes) if p.parameters.get('crossing') != 'road'])


def test_bridge_chapel_damage():
    from core.architecture.brueckenkapelle import intact, clear, route
    parts = build_document(BuildRequest(product=SWABIA, seed=41)).placements
    assert intact(parts)
    for tag in ('chapel_bed','sanctuary','loft_step'):
        lost = next(p.parameters[tag] for p in parts if tag in p.parameters)
        assert not intact([p for p in parts if p.parameters.get(tag) != lost])
    key = next(p for p in parts if p.parameters.get('pilgrim') and p.parameters.get('keystone'))
    assert not intact([p for p in parts if p is not key])
    boxes = [Bounds.of(p) for p in parts]
    assert clear(boxes)
    for i in (0,1,12,24,25):
        assert not clear(boxes + [list(route())[i]])


def test_powder_way_damage():
    from core.architecture.salient import intact, clear, route
    parts = build_document(BuildRequest(product=SWABIA, seed=41)).placements
    assert intact(parts)
    for y in (8,14):
        key = next(p for p in parts if p.parameters.get('opening_id') == f'powder:{y}:8'
                   and p.parameters.get('keystone'))
        assert not intact([p for p in parts if p is not key])
    boxes = [Bounds.of(p) for p in parts]
    assert clear(boxes)
    damaged = [p for p in parts if p.parameters.get('powder_flag') != (10,1)]
    assert not intact(damaged)
    assert not clear([Bounds.of(p) for p in damaged])
    for lane in (*route(), Bounds((32,11,51),(33,13,52))):
        assert not clear(boxes + [lane])


def test_zeughaus_damage():
    from core.architecture.arsenal import intact, clear
    parts = build_document(BuildRequest(product=SWABIA, seed=41)).placements
    assert intact(parts)
    boxes = [Bounds.of(p) for p in parts]
    assert clear(boxes)
    for name in ('store:36:9','store:44:13','zeughaus'):
        key = next(p for p in parts if p.parameters.get('opening_id') == name and p.parameters.get('keystone'))
        assert not intact([p for p in parts if p is not key])
    for flight in (0,1):
        damaged = [p for p in parts if p.parameters.get('gun_flag') != (flight,11,1)]
        assert not intact(damaged)
        assert not clear([Bounds.of(p) for p in damaged])
    for x,y,z in ((43,8,53),(30,7,55),(20,5,57),(36,3,59),(44,2,69),(36,2,77),(40,2,97)):
        assert not clear(boxes + [Bounds((x,y,z),(x+.5,y+1,z+.5))])


def test_library_damage():
    from core.architecture.royal_library import intact, clear, route
    parts = build_document(BuildRequest(product=SWABIA, seed=41)).placements
    assert intact(parts)
    boxes = [Bounds.of(p) for p in parts]
    assert clear(boxes)
    for tag,value in [('folio_step',(39,12)),('folio_step',(51,38)),('desk',(1,20,16)),
                      ('folio_vault',(9,12)),('opening_id','folio:1'),('opening_id','stack:-1:20:24')]:
        lost = next(p for p in parts if p.parameters.get(tag)==value and
                    (tag!='opening_id' or p.parameters.get('keystone')))
        assert not intact([p for p in parts if p is not lost])
    for lane in route():
        assert not clear(boxes+[lane])
