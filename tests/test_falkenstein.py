from core.architecture import BuildRequest
from core.architecture.germancastles import SWABIA, build_document
from core.architecture.falkenstein import intact, faults, route
from core.architecture.grammar import Bounds


def test_radial_battery():
    parts = build_document(BuildRequest(product=SWABIA,seed=41,detail='concept')).placements
    parts = [p for p in parts if p.position[2]>97]
    assert intact(parts)
    boxes = list(map(Bounds.of,parts))
    assert not list(faults(boxes))
    for tag in ('haul','ordnance','keystone'):
        candidates = [p for p in parts if tag in p.parameters and
                      (tag!='keystone' or p.parameters.get('falk') and p.parameters[tag])]
        assert len(candidates)=={'haul':200,'ordnance':20,'keystone':98}[tag]
        subset = [p for p in parts if 'haul' in p.parameters or 'ordnance' in p.parameters or p.parameters.get('keystone')]
        for lost in candidates:
            assert not intact(p for p in subset if p is not lost)
    for lane in list(route())[::10]:
        assert next(faults(boxes+[lane]),None) is not None


def test_dynastic_chapel():
    from core.architecture import adler
    parts = build_document(BuildRequest(product=SWABIA,seed=41,detail='concept')).placements
    fabric = [p for p in parts if 'adler_piece' in p.parameters or
              p.parameters.get('adler') and p.parameters.get('keystone')]
    assert len(fabric) == 285 and adler.intact(fabric)
    for lost in fabric:
        assert not adler.intact(p for p in fabric if p is not lost)
    boxes = [Bounds.of(p) for p in parts if p.position[2]>100 and p.position[0]<26]
    assert not list(adler.faults(boxes))
    for lane in list(adler.routes())[:10]+list(adler.routes())[15::21]:
        assert lane in adler.faults(boxes+[lane])


def test_panzerhof():
    from core.architecture import panzerhof as court
    parts = build_document(BuildRequest(product=SWABIA,seed=41,detail='concept')).placements
    fabric = [p for p in parts if 'panzer' in p.parameters or
              p.parameters.get('panzer_key') and p.parameters.get('keystone')]
    assert len(fabric) == 459 and court.intact(fabric)
    for lost in fabric:
        assert not court.intact(p for p in fabric if p is not lost)
    boxes = [Bounds.of(p) for p in parts if p.position[0]>55 and p.position[2]>106]
    errors = list(court.faults(boxes))
    assert not errors, [(e,[b for b in boxes if b.intersects(e)][:2]) for e in errors[:5]]
    for lane in list(court.routes())[:16]+list(court.routes())[16::11]:
        assert lane in court.faults(boxes+[lane])


def test_riding_school():
    from core.architecture import reitschule as school
    parts = build_document(BuildRequest(product=SWABIA,seed=41,detail='concept')).placements
    fabric = [p for p in parts if 'ride' in p.parameters or
              p.parameters.get('ride_key') and p.parameters.get('keystone')]
    assert len(fabric) == 633 and school.intact(fabric)
    for lost in fabric:
        assert not school.intact(p for p in fabric if p is not lost)
    boxes = [Bounds.of(p) for p in parts if p.position[0]>101]
    errors = list(school.faults(boxes))
    assert not errors, [(e,[b for b in boxes if b.intersects(e)][:2]) for e in errors[:5]]
    for lane in list(school.routes())[::4]:
        assert lane in school.faults(boxes+[lane])


def test_donner():
    from core.architecture import donner
    parts = build_document(BuildRequest(product=SWABIA, seed=41, detail='concept')).placements
    fabric = [p for p in parts if 'donner' in p.parameters or
              p.parameters.get('thunder') and p.parameters.get('keystone')]
    assert len(fabric) == 744 and donner.intact(fabric)
    for lost in fabric:
        assert not donner.intact(p for p in fabric if p is not lost)
    boxes = [Bounds.of(p) for p in parts if p.position[2]>135 and p.position[0]>114]
    errors = list(donner.faults(boxes))
    assert not errors, [(e,[b for b in boxes if b.intersects(e)][:2]) for e in errors[:5]]
    for lane in list(donner.routes())[::12]:
        assert lane in donner.faults(boxes+[lane])
    for lane in list(donner.routes())[::44]:
        bed = next(b for b in boxes if abs(b.high[1]-lane.low[1])<1e-5 and
                   b.overlap(lane,0)>.05 and b.overlap(lane,2)>.05)
        assert lane in donner.faults(b for b in boxes if b is not bed)


def test_schildrad():
    from core.architecture import schildrad
    parts = build_document(BuildRequest(product=SWABIA, seed=41, detail='concept')).placements
    fabric = [p for p in parts if 'wheel' in p.parameters or
              p.parameters.get('proof_key') and p.parameters.get('keystone')]
    assert len(fabric) == 298 and schildrad.intact(fabric)
    for lost in fabric:
        assert not schildrad.intact(p for p in fabric if p is not lost)
    boxes = [Bounds.of(p) for p in parts if p.position[2]>145 and p.position[0]>175]
    errors = list(schildrad.faults(boxes))
    assert not errors, [(e,[b for b in boxes if b.intersects(e)][:2]) for e in errors[:5]]
    for lane in list(schildrad.routes())[::5]:
        assert lane in schildrad.faults(boxes+[lane])
    for lane in list(schildrad.routes())[::14]:
        bed = next(b for b in boxes if abs(b.high[1]-lane.low[1])<1e-5 and
                   b.overlap(lane,0)>.05 and b.overlap(lane,2)>.05)
        assert lane in schildrad.faults(b for b in boxes if b is not bed)


def test_lazarett():
    from core.architecture import lazarett
    parts = build_document(BuildRequest(product=SWABIA, seed=41, detail='concept')).placements
    fabric = [p for p in parts if 'track' in p.parameters or 'cot' in p.parameters or
              p.parameters.get('ward_key') and p.parameters.get('keystone')]
    assert len(fabric) == 446 and lazarett.intact(fabric)
    for lost in fabric:
        assert not lazarett.intact(p for p in fabric if p is not lost)
    boxes = [Bounds.of(p) for p in parts if p.position[2]>145 and p.position[0]>222]
    errors = list(lazarett.faults(boxes))
    assert not errors, [(e,[b for b in boxes if b.intersects(e)][:2]) for e in errors[:5]]
    for lane in list(lazarett.routes())[::5]:
        assert lane in lazarett.faults(boxes+[lane])
    for lane in list(lazarett.routes())[::14]:
        bed = next(b for b in boxes if abs(b.high[1]-lane.low[1])<1e-5 and
                   b.overlap(lane,0)>.05 and b.overlap(lane,2)>.05)
        assert lane in lazarett.faults(b for b in boxes if b is not bed)


def test_hirsch():
    from core.architecture import hirsch
    parts = build_document(BuildRequest(product=SWABIA, seed=41, detail='concept')).placements
    fabric = [p for p in parts if 'hunt' in p.parameters or
              p.parameters.get('keystone') and str(p.parameters['opening_id']).startswith('hirsch.')]
    assert len(fabric) == 334 and hirsch.intact(fabric)
    for lost in fabric:
        assert not hirsch.intact(p for p in fabric if p is not lost)
    boxes = [Bounds.of(p) for p in parts if p.position[0]>297]
    from core.architecture.members import oversized
    assert not oversized([p for p in parts if p.position[0]>302], {"crag"})
    assert sum(b.low[0]>=302 for b in boxes)>10000
    errors = list(hirsch.faults(boxes))
    assert not errors, [(e,[b for b in boxes if b.intersects(e)][:2]) for e in errors[:4]]
    for lane in list(hirsch.routes())[::4]:
        assert lane in hirsch.faults(boxes+[lane])
    for lane in list(hirsch.routes())[::10]:
        bed = next(b for b in boxes if abs(b.high[1]-lane.low[1])<1e-5 and
                   b.overlap(lane,0)>.05 and b.overlap(lane,2)>.05)
        assert lane in hirsch.faults(b for b in boxes if b is not bed)


def test_falkenhof():
    from core.architecture import falkenhof
    parts = build_document(BuildRequest(product=SWABIA, seed=41, detail='concept')).placements
    fabric = [p for p in parts if 'falcon' in p.parameters or
              p.parameters.get('keystone') and str(p.parameters['opening_id']).startswith('mews.')]
    assert len(fabric) == 474 and falkenhof.intact(fabric)
    for lost in fabric:
        assert not falkenhof.intact(p for p in fabric if p is not lost)
    boxes = [Bounds.of(p) for p in parts if p.position[0]>407]
    from core.architecture.members import oversized
    assert not oversized([p for p in parts if p.position[0]>408], {"crag"})
    assert sum(b.low[0]>=408 for b in boxes)>10000
    errors = list(falkenhof.faults(boxes))
    assert not errors, [(e,[b for b in boxes if b.intersects(e)][:2]) for e in errors[:4]]
    for lane in list(falkenhof.routes())[::4]:
        assert lane in falkenhof.faults(boxes+[lane])
    for lane in list(falkenhof.routes())[::10]:
        bed = next(b for b in boxes if abs(b.high[1]-lane.low[1])<1e-5 and
                   b.overlap(lane,0)>.05 and b.overlap(lane,2)>.05)
        assert lane in falkenhof.faults(b for b in boxes if b is not bed)


def test_rossburg():
    from core.architecture import rossburg
    from core.architecture.members import oversized
    parts = build_document(BuildRequest(product=SWABIA,seed=41,detail='concept')).placements
    east = [p for p in parts if p.position[0]>538]
    assert len(east)>40000 and not oversized(east, {'crag'})
    fabric = [p for p in east if 'ross' in p.parameters or
              p.parameters.get('keystone') and str(p.parameters['opening_id']).startswith('ross.')]
    assert len(fabric)==876 and rossburg.intact(fabric)
    for lost in fabric:
        assert not rossburg.intact(p for p in fabric if p is not lost)
    boxes = list(map(Bounds.of,east))
    assert not list(rossburg.faults(boxes))
    for lane in list(rossburg.routes())[::5]:
        assert lane in rossburg.faults(boxes+[lane])
        bed = next(b for b in boxes if abs(b.high[1]-lane.low[1])<1e-5 and
                   b.overlap(lane,0)>.05 and b.overlap(lane,2)>.05)
        assert lane in rossburg.faults(b for b in boxes if b is not bed)


def test_brunnen():
    from core.architecture import brunnen as b
    from core.architecture.members import oversized
    parts = build_document(BuildRequest(product=SWABIA,seed=41,detail='concept')).placements
    east = [p for p in parts if p.position[0]>594]
    assert len(east)>10000 and not oversized(east, {'crag'})
    fabric = [p for p in east if b.mark(p)]
    assert b.intact(fabric),len(fabric)
    for lost in fabric:
        assert not b.intact(p for p in fabric if p is not lost)
    boxes=list(map(Bounds.of,east))
    errors=list(b.faults(boxes))
    assert not errors, [(e,[q for q in boxes if q.intersects(e)][:2]) for e in errors[:4]]
    for lane in list(b.routes())[::10]:
        assert lane in b.faults(boxes+[lane])
    for lane in list(b.routes())[:34:6]:
        bed=next(q for q in boxes if abs(q.high[1]-lane.low[1])<1e-5 and
                 q.overlap(lane,0)>.05 and q.overlap(lane,2)>.05)
        assert lane in b.faults(q for q in boxes if q is not bed)


def test_schiene():
    from collections import Counter
    from core.architecture import schiene as b
    from core.architecture.members import oversized
    parts = build_document(BuildRequest(product=SWABIA,seed=41,detail='concept')).placements
    east = [p for p in parts if p.position[0]>605 and p.position[2]<132]
    fabric = [p for p in east if b.mark(p)]
    assert b.intact(fabric), Counter(b.mark(p)[0] for p in fabric)
    from core.architecture.masonry import placement_is_masonry_cube, placement_is_oversized
    assert not any(placement_is_oversized(p) for p in east if placement_is_masonry_cube(p))
    big = oversized(east, {'crag'})
    assert len(east)>10000 and not big, [(p.role,p.dimensions) for p in big[:5]]
    boxes=list(map(Bounds.of,east))
    errors=list(b.faults(boxes))
    assert not errors, [(e,[q for q in boxes if q.intersects(e)][:2]) for e in errors[:4]]
    for lost in fabric:
        assert not b.intact(p for p in fabric if p is not lost)
    lanes=list(b.routes())
    assert list(b.faults(boxes+lanes))==lanes
    for lane in lanes[::16]:
        bed=next(q for q in boxes if abs(q.high[1]-lane.low[1])<1e-5 and
                 q.overlap(lane,0)>.05 and q.overlap(lane,2)>.05)
        assert lane in b.faults(q for q in boxes if q is not bed)


def test_reitfels():
    from collections import Counter
    from core.architecture import reitfels as b
    from core.architecture.members import oversized
    parts = build_document(BuildRequest(product=SWABIA,seed=41,detail='concept')).placements
    east = [p for p in parts if p.position[0]>704]
    fabric = [p for p in east if b.mark(p)]
    assert b.intact(fabric), Counter(b.mark(p)[0] for p in fabric)
    from core.architecture.masonry import placement_is_masonry_cube, placement_is_oversized
    assert not any(placement_is_oversized(p) for p in east if placement_is_masonry_cube(p))
    big = oversized(east, {'crag'})
    assert len(east)>10000 and not big, [(p.role,p.dimensions) for p in big[:5]]
    boxes=list(map(Bounds.of,east))
    errors=list(b.faults(boxes))
    assert not errors, [(e,[q for q in boxes if q.intersects(e)][:2]) for e in errors[:4]]
    for lost in fabric:
        assert not b.intact(p for p in fabric if p is not lost)
    lanes=list(b.routes())
    assert list(b.faults(boxes+lanes))==lanes
    for lane in lanes[::11]:
        bed=next(q for q in boxes if abs(q.high[1]-lane.low[1])<1e-5 and
                 q.overlap(lane,0)>.05 and q.overlap(lane,2)>.05)
        assert lane in b.faults(q for q in boxes if q is not bed)


def test_gusswerk():
    from collections import Counter
    from core.architecture import gusswerk as b
    from core.architecture.members import oversized
    parts = build_document(BuildRequest(product=SWABIA,seed=41,detail='concept')).placements
    east = [p for p in parts if p.position[0]>752]
    fabric = [p for p in east if b.mark(p)]
    assert b.intact(fabric), Counter(b.mark(p)[0] for p in fabric)
    from core.architecture.masonry import placement_is_masonry_cube, placement_is_oversized
    assert not any(placement_is_oversized(p) for p in east if placement_is_masonry_cube(p))
    big = oversized(east, {'crag'})
    assert len(east)>10000 and not big, [(p.role,p.dimensions) for p in big[:5]]
    boxes=list(map(Bounds.of,east))
    errors=list(b.faults(boxes))
    assert not errors, [(e,[q for q in boxes if q.intersects(e)][:2]) for e in errors[:4]]
    for lost in fabric:
        assert not b.intact(p for p in fabric if p is not lost)
    lanes=list(b.routes())
    assert list(b.faults(boxes+lanes))==lanes
    for lane in lanes[::5]:
        bed=next(q for q in boxes if abs(q.high[1]-lane.low[1])<1e-5 and
                 q.overlap(lane,0)>.05 and q.overlap(lane,2)>.05)
        assert lane in b.faults(q for q in boxes if q is not bed)


def test_zugturm():
    from collections import Counter
    from core.architecture import zugturm as b
    from core.architecture.members import oversized
    parts = build_document(BuildRequest(product=SWABIA,seed=41,detail='concept')).placements
    east = [p for p in parts if p.position[0]>844]
    fabric = [p for p in east if b.mark(p)]
    assert b.intact(fabric), Counter(b.mark(p)[0] for p in fabric)
    from core.architecture.masonry import placement_is_masonry_cube, placement_is_oversized
    assert not any(placement_is_oversized(p) for p in east if placement_is_masonry_cube(p))
    big = oversized(east, {'crag'})
    assert len(east)>10000 and not big, [(p.role,p.dimensions) for p in big[:5]]
    boxes=list(map(Bounds.of,east))
    errors=list(b.faults(boxes))
    assert not errors, [(e,[q for q in boxes if q.intersects(e)][:2]) for e in errors[:4]]
    for lost in fabric:
        assert not b.intact(p for p in fabric if p is not lost)
    lanes=list(b.routes())
    assert list(b.faults(boxes+lanes))==lanes
    for lane in lanes[::3]:
        bed=next(q for q in boxes if abs(q.high[1]-lane.low[1])<1e-5 and
                 q.overlap(lane,0)>.05 and q.overlap(lane,2)>.05)
        assert lane in b.faults(q for q in boxes if q is not bed)


def test_greifenring():
    from collections import Counter
    from core.architecture import greifenring as b
    from core.architecture.members import oversized
    parts = build_document(BuildRequest(product=SWABIA,seed=41,detail='concept')).placements
    east = [p for p in parts if p.position[0]>910]
    fabric = [p for p in east if b.mark(p)]
    assert b.intact(fabric), Counter(b.mark(p)[0] for p in fabric)
    from core.architecture.masonry import placement_is_masonry_cube, placement_is_oversized
    assert not any(placement_is_oversized(p) for p in east if placement_is_masonry_cube(p))
    big = oversized(east, {'crag'})
    assert len(east)>10000 and not big, [(p.role,p.dimensions) for p in big[:5]]
    boxes=list(map(Bounds.of,east))
    errors=list(b.faults(boxes))
    assert not errors, [(e,[q for q in boxes if q.intersects(e)][:2]) for e in errors[:4]]
    for lost in fabric:
        assert not b.intact(p for p in fabric if p is not lost)
    lanes=list(b.routes())
    assert list(b.faults(boxes+lanes))==lanes
    for lane in lanes:
        bed=next(q for q in boxes if abs(q.high[1]-lane.low[1])<1e-5 and
                 q.overlap(lane,0)>.05 and q.overlap(lane,2)>.05)
        assert lane in b.faults(q for q in boxes if q is not bed)
