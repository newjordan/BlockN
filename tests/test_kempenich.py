from core.architecture import BuildRequest
from core.architecture.germancastles import EIFEL, build_document
from core.architecture.kempenich import Bounds, intact, passage


def test_house_damage():
    parts = build_document(BuildRequest(product=EIFEL, seed=41)).placements
    assert intact(parts)
    for tag, value in [('vice', 14), ('newel', 5), ('opening_id', 'solar:4:0')]:
        lost = next(p for p in parts if p.parameters.get(tag) == value
                    and (tag != 'opening_id' or p.parameters.get('keystone')))
        assert not intact([p for p in parts if p is not lost])
    boxes = [Bounds.of(p) for p in parts]
    assert passage(boxes)
    assert not passage(boxes + [Bounds((6, 13.38, 7), (7, 16, 9))])
    assert not passage([b for p, b in zip(parts, boxes) if not p.parameters.get('threshold')])


def test_cookhouse_damage():
    from core.architecture import river_kitchen as kitchen
    parts = build_document(BuildRequest(product=EIFEL, seed=41)).placements
    assert kitchen.intact(parts)
    for key in ('oven:1', 'web:7', 'wharf:3:2', 'light:1:3'):
        assert not kitchen.intact([p for p in parts if not (p.parameters.get('keystone')
                                   and p.parameters.get('opening_id') == key)])
    broken = [p for p in parts if p.parameters.get('quay') != -10]
    assert not kitchen.intact(broken)
    assert not kitchen.passage([Bounds.of(p) for p in broken])
    boxes = [Bounds.of(p) for p in parts]
    assert kitchen.passage(boxes)
    for x, y, z in [(11, 14, 28), (-11, 8, 28), (0, 5, 31.5), (6, 3, 33), (-6, 5, 28)]:
        assert not kitchen.passage(boxes + [Bounds((x, y, z), (x+.3, y+.3, z+.3))])


def test_river_gallery_damage():
    from core.architecture import river_gallery as walk
    parts = build_document(BuildRequest(product=EIFEL, seed=41)).placements
    assert walk.intact(parts)
    boxes = [Bounds.of(p) for p in parts]
    assert walk.passage(boxes)
    for tag, key in [('opening_id','foot:1'), ('opening_id','walk:15'), ('opening_id','east:2'),
                     ('offset_cap',(3,2,0)), ('river_step',(26,2))]:
        lost = next(i for i,p in enumerate(parts) if p.parameters.get(tag) == key
                    and (tag != 'opening_id' or p.parameters.get('keystone')))
        assert not walk.intact(parts[:lost]+parts[lost+1:])
        if tag == 'river_step':
            assert not walk.passage(boxes[:lost]+boxes[lost+1:])
    for x,y,z in [(15,1,36),(20,1,40),(20,6,30),(20,9,7)]:
        assert not walk.passage(boxes+[Bounds((x,y,z),(x+.3,y+.3,z+.3))])


def test_bread_quay_damage():
    from core.architecture import eltz_bakery as bakery
    parts = build_document(BuildRequest(product=EIFEL, seed=41)).placements
    boxes = [Bounds.of(p) for p in parts]
    assert bakery.intact(parts)
    assert bakery.passage(boxes)
    for key in ('flood:1:4', 'cross:1:0', 'bread:-1:5', 'fire:1', 'bake:-1', 'kiln:1:3'):
        lost = next(i for i,p in enumerate(parts) if p.parameters.get('keystone') and p.parameters.get('opening_id') == key)
        assert not bakery.intact(parts[:lost]+parts[lost+1:])
    lost = next(i for i,p in enumerate(parts) if p.parameters.get('bread_step') == (10,1))
    assert not bakery.intact(parts[:lost]+parts[lost+1:])
    assert not bakery.passage(boxes[:lost]+boxes[lost+1:])
    for x,y,z in [(5,3,40),(5,5,43),(0,5,45),(5,15,52),(-5,7,52),(8,5.5,53),(-8,5.5,50)]:
        assert not bakery.passage(boxes+[Bounds((x,y,z),(x+.3,y+.3,z+.3))])


def test_pfennig_house_damage():
    from core.architecture import eltz_toll as toll
    parts = build_document(BuildRequest(product=EIFEL, seed=41)).placements
    boxes = [Bounds.of(p) for p in parts]
    assert toll.intact(parts)
    assert not list(toll.faults(boxes))
    for key in ('toll:12','lock:0','specie:-1:4','specie:1:15','landing:1','exchange:10','mint:53.5:0'):
        lost = next(i for i,p in enumerate(parts) if p.parameters.get('keystone') and p.parameters.get('opening_id') == key)
        assert not toll.intact(parts[:lost]+parts[lost+1:])
    for s in (-1,1):
        lost = next(i for i,p in enumerate(parts) if p.parameters.get('mint_step') == (s,19))
        assert not toll.intact(parts[:lost]+parts[lost+1:])
        assert list(toll.faults(boxes[:lost]+boxes[lost+1:])) == [f'step:{s}:19']
    for x,y,z in [(-6,1,39),(-30,1,40),(-24.75,1,47),(-17.25,1,43),(-12,5,46),
                  (-30,7,50),(-28.5,8,52),(-13.5,8,52),(-21,8,42)]:
        assert list(toll.faults(boxes+[Bounds((x,y,z),(x+.3,y+.3,z+.3))]))


def test_high_kitchen_damage():
    from core.architecture import eltz_banquet as kitchen
    parts = build_document(BuildRequest(product=EIFEL, seed=41)).placements
    boxes = [Bounds.of(p) for p in parts]
    stones = [p for p in parts if 'hood' in p.parameters or
              (p.parameters.get('banquet') and p.parameters.get('keystone'))]
    assert kitchen.intact(parts) and kitchen.intact(stones)
    assert not list(kitchen.faults(boxes))
    for i in range(len(stones)):
        assert not kitchen.intact(stones[:i]+stones[i+1:])
    for x,y,z in [(12,14,9),(14.5,14,10),(21,14,10),(30,14,10),(34,14,6),
                  (36,14,15),(42,14,5),(37,3,5),(45,16,5),(45,27,15)]:
        assert list(kitchen.faults(boxes+[Bounds((x,y,z),(x+.2,y+.2,z+.2))]))
    assert 'bridge' in kitchen.faults([b for p,b in zip(parts,boxes) if p.parameters.get('lintel') != 6])


def test_silbergrat_damage():
    from core.architecture import eltz_mint as mint
    parts = build_document(BuildRequest(product=EIFEL, seed=41)).placements
    boxes = [Bounds.of(p) for p in parts]
    assert not list(mint.faults(boxes))
    stones = [p for p in parts if 'die_block' in p.parameters or 'silver_rise' in p.parameters
              or (p.parameters.get('silver') and p.parameters.get('keystone'))]
    assert mint.intact(stones)
    for i in range(len(stones)):
        assert not mint.intact(stones[:i]+stones[i+1:])
    assert 'rise:10' in mint.faults([b for p,b in zip(parts,boxes) if p.parameters.get('silver_rise') != 11])
    for x,y,z in [(-21,8,53),(-21,11,61),(-21,13,68),(-23,13,71)]+[
            (a,y,z) for a in (-25.75,-16.25) for y,z in [(13,80),(14,90),(28,92)]]:
        assert list(mint.faults(boxes+[Bounds((x,y,z),(x+.2,y+.2,z+.2))]))


def test_wollhof_damage():
    from core.architecture import wollhof
    parts = build_document(BuildRequest(product=EIFEL, seed=41)).placements
    boxes = [Bounds.of(p) for p in parts]
    assert not list(wollhof.faults(boxes))
    stones = [p for p in parts if any(k in p.parameters for k in ('wool_step','ell','board'))
              or (p.parameters.get('wool') and p.parameters.get('keystone'))]
    assert wollhof.intact(parts) and wollhof.intact(stones)
    for i in range(len(stones)):
        assert not wollhof.intact(stones[:i]+stones[i+1:])
    for s in (-1,1):
        assert f'rise:{s}:19' in wollhof.faults([b for p,b in zip(parts,boxes)
                                                if p.parameters.get('wool_step') != (s,19,1)])
    for x,y,z in [(-34,1,39),(-70,1,39),(-67,8,33),(-69,8,23.5)]+[
            (x,1,z) for x in range(-58,-37,4) for z in (36.5,41.5)]+[
            (x,5,30) for x in (-71,-63)]:
        assert list(wollhof.faults(boxes+[Bounds((x,y,z),(x+.2,y+.2,z+.2))]))
