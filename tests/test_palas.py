from core.architecture import BuildRequest
from core.architecture.germancastles import BAVARIA, build_document
from core.architecture.palas import intact, passage
from core.architecture.grammar import Bounds


def test_singers_hall_damage():
    parts = build_document(BuildRequest(product=BAVARIA, seed=41)).placements
    assert intact(parts)
    for tag in ('barrel', 'palas_order'):
        lost = next(p for p in parts if tag in p.parameters and p.parameters.get('keystone'))
        assert not intact([p for p in parts if p is not lost])
    boxes = [Bounds.of(p) for p in parts]
    assert passage(boxes)
    assert not passage(boxes + [Bounds((-25, 34, -5.5), (-23, 37, -5.3))])


def test_throne_hall_damage():
    from core.architecture.throne import intact, clear, route
    parts = build_document(BuildRequest(product=BAVARIA, seed=41)).placements
    assert intact(parts)
    for tag in ('royal_vault', 'conch', 'royal_rise', 'dais', 'imperial_order', 'tessera', 'cathedra'):
        lost = next(p.parameters[tag] for p in parts if tag in p.parameters)
        assert not intact([p for p in parts if p.parameters.get(tag) != lost])
    boxes = [Bounds.of(p) for p in parts]
    assert clear(boxes)
    for i in (10, 78, 115, 140, 180, 201, 205):
        assert not clear(boxes + [list(route())[i]])


def test_lake_stair_damage():
    import numpy as np
    import trimesh
    from core.architecture.belvedere import intact, clear
    from core.architecture.castleworks import vertices

    parts = build_document(BuildRequest(product=BAVARIA, seed=41)).placements
    assert intact(parts)
    for tag, index in [('vice',75), ('landing',21), ('cupola',17), ('lantern_arch',6)]:
        assert not intact([p for p in parts if p.parameters.get(tag) != index])

    def triangles(p):
        if p.block_type == 'MESH':
            return np.asarray(vertices(p))[p.parameters['faces']]
        return trimesh.creation.box(p.dimensions).triangles+p.position

    area = Bounds((-32.5,33,-21),(-24.5,61,-8))
    tri = np.concatenate([triangles(p) for p in parts if area.intersects(Bounds.of(p))])
    assert clear(tri)
    for center in [(-28.5,35,-12),(-28.5,40,-12),(-28.5,46.8,-18),(-28.5,58,-19.6)]:
        obstacle = trimesh.creation.box((1,1,1)).triangles+center
        assert not clear(np.concatenate([tri,obstacle]))


def test_carriage_gate_damage():
    from core.architecture.carriage import intact, clear, route
    parts = build_document(BuildRequest(product=BAVARIA, seed=41)).placements
    assert intact(parts)
    for tag in ('carriage', 'processional', 'red_step', 'turn'):
        lost = next(p for p in parts if tag in p.parameters and p.parameters.get('keystone', tag in ('red_step','turn')))
        damaged = [p for p in parts if p.parameters.get(tag) != lost.parameters[tag]] if tag in ("turn", "red_step") else [p for p in parts if p is not lost]
        assert not intact(damaged)
    import numpy as np
    from core.architecture.castleworks import vertices
    boxes = []
    for p in parts:
        if p.dimensions[0] > 150:
            for t in np.asarray(vertices(p))[p.parameters["faces"]]:
                boxes.append(Bounds(t.min(0), t.max(0)))
        else:
            boxes.append(Bounds.of(p))
    assert clear(boxes)
    for i in (0,1,45,191):
        assert not clear(boxes + [list(route())[i]])


def test_venus_damage():
    from core.architecture.grotto import intact, clear, route
    parts = build_document(BuildRequest(product=BAVARIA, seed=41)).placements
    assert intact(parts)
    for tag in ('headwater','spill','pool','winter_ring','venus'):
        lost = next(p for p in parts if tag in p.parameters and (tag!='venus' or p.parameters.get('keystone')))
        assert not intact([p for p in parts if p is not lost])
    boxes = [Bounds.of(p) for p in parts]
    for f in route():
        assert not [(p.id,b) for p,b in zip(parts,boxes) if f.intersects(b)], f
        assert not clear(boxes+[f])
    assert clear(boxes)


def test_coachcourt_damage():
    from core.architecture.coachcourt import intact, clear, route
    from core.architecture.castleworks import vertices
    import numpy as np
    parts = build_document(BuildRequest(product=BAVARIA, seed=41)).placements
    fabric = [p for p in parts if any(k.startswith('coach_') for k in p.parameters)]
    assert intact(fabric)
    for p in fabric:
        q = p.parameters
        if q.get('keystone') or q.get('coach_ring',[None])[-1]==8 or 'coach_flag' in q:
            assert not intact([t for t in fabric if t is not p])
    assert not intact([p for p in fabric if p.parameters.get('coach_facet')!=13])
    boxes = []
    for p in parts:
        if p.role=='crag' and 'faces' in p.parameters:
            boxes.extend(Bounds(t.min(0),t.max(0)) for t in np.asarray(vertices(p))[p.parameters['faces']] if t[:,0].max()>66)
        elif Bounds.of(p).high[0]>66:
            boxes.append(Bounds.of(p))
    for f in route():
        assert not [b for b in boxes if f.intersects(b)][:2], f
    assert clear(boxes)
    for i in (0,1,6,33,34,46,65,-2,-1):
        assert not clear(boxes+[list(route())[i]])


def test_hesperides_damage():
    from core.architecture.hesperides import intact, clear, route
    from core.architecture.grammar import paved_below
    parts = build_document(BuildRequest(product=BAVARIA, seed=41)).placements
    fabric = [p for p in parts if any(k in p.parameters for k in
              ('hesper','duct','hearth','citrus_step','citrus_roof'))]
    assert intact(fabric)
    for tag in ('duct','hearth','citrus_step','citrus_roof'):
        value = next(p.parameters[tag] for p in fabric if tag in p.parameters)
        assert not intact([p for p in fabric if p.parameters.get(tag)!=value])
    for lost in fabric:
        if lost.parameters.get('keystone'):
            assert not intact([p for p in fabric if p is not lost])
    boxes = [Bounds.of(p) for p in parts if p.position[1]>30 and p.position[2]>15]
    for f in route():
        assert paved_below(f,boxes), f
        assert not [b for b in boxes if f.intersects(b)][:2], f
    assert clear(boxes)
    for i in (0,1,17,33,50,65,66,67,*range(68,76)):
        assert not clear(boxes+[list(route())[i]])


def test_lohengrin_damage():
    from core.architecture.lohengrin import intact, clear, route
    parts = build_document(BuildRequest(product=BAVARIA, seed=41)).placements
    fabric = [p for p in parts if p.position[2]>43]
    assert intact(fabric)
    for tag in ('scene_step','stall','rake','box_seat','opera_vault','stage','scene_pipe'):
        value = next(p.parameters[tag] for p in fabric if tag in p.parameters)
        assert not intact([p for p in fabric if p.parameters.get(tag)!=value])
    for p in fabric:
        if p.parameters.get('opera') and p.parameters.get('keystone'):
            assert not intact([q for q in fabric if q is not p])
    boxes = [Bounds.of(p) for p in parts if p.position[2]>36 and p.position[1]>26]
    assert clear(boxes)
    paths = list(route())
    for i in (0,1,15,30,31,32,33,34,35,36,48,67,68,71,72,84,103,104):
        assert not clear(boxes+[paths[i]])
    for i in (5,19,46,82):
        foot = paths[i]
        assert not clear([b for b in boxes if abs(b.high[1]-foot.low[1])>1e-5
                          or b.overlap(foot,2)<.01 or b.overlap(foot,0)<.01])


def test_kundry_damage():
    from core.architecture.kundry import intact, clear, route, CENTER
    parts = build_document(BuildRequest(product=BAVARIA, seed=41)).placements
    fabric = [p for p in parts if p.position[2]>80.4]
    assert intact(fabric)
    keys = [p for p in fabric if p.parameters.get('fly') and p.parameters.get('keystone')]
    assert len(keys)==152
    for lost in keys:
        assert not intact(p for p in fabric if p is not lost)
    for tag in ('wardrobe_step','robe','carriage_deck','fly_beam','fall','return_line','ballast','fly_shell'):
        value = next(p.parameters[tag] for p in fabric if tag in p.parameters)
        assert not intact(p for p in fabric if p.parameters.get(tag)!=value)
    boxes = [Bounds.of(p) for p in parts if p.position[2]>76 and p.position[1]>26]
    assert clear(boxes)
    paths = list(route())
    for i in (0,1,2,4,19,33,34,36,39,40,41,43,58,72,73,75,78,79):
        assert not clear(boxes+[paths[i]])
    for s in (-1,1):
        assert not clear(boxes+[Bounds((CENTER+4*s,45,91),(CENTER+4*s+1,46,92))])
    for i in (19,36,39,58,75,78):
        foot = paths[i]
        assert not clear([b for b in boxes if abs(b.high[1]-foot.low[1])>1e-5
                          or b.overlap(foot,2)<.01 or b.overlap(foot,0)<.01])


def test_melusine_damage():
    from core.architecture.melusine import intact, clear, route
    parts = build_document(BuildRequest(product=BAVARIA, seed=41)).placements
    fabric = [p for p in parts if p.position[2]>104.4]
    assert len(fabric)>10000 and intact(fabric)
    tags = ('walk_shell','greenhouse','garden_step','topiary','quay','pendant','bollard')
    keys = [p for p in fabric if p.parameters.get('garden') and p.parameters.get('keystone')]
    assert len(keys)==228
    relevant = keys+[p for p in fabric if p.parameters.keys() & set(tags)]
    assert intact(relevant)
    for lost in keys:
        assert not intact(p for p in relevant if p is not lost)
    for tag in tags:
        value = next(p.parameters[tag] for p in relevant if tag in p.parameters)
        assert not intact(p for p in relevant if p.parameters.get(tag)!=value)
    boxes = [Bounds.of(p) for p in parts if p.position[2]>100 and p.position[1]>18 and not p.parameters.get('echo')]
    assert clear(boxes)
    paths = list(route())
    assert len(paths)==176
    for i in (0,2,15,41,67,81,83,84,97,123,149,163,165,166,168,171,174,175):
        assert not clear(boxes+[paths[i]])
    for i in (2,41,84,149,166,174,175):
        foot = paths[i]
        assert not clear([b for b in boxes if abs(b.high[1]-foot.low[1])>1e-5
                          or b.overlap(foot,2)<.01 or b.overlap(foot,0)<.01])


def test_echo_damage():
    from core.architecture.echo import intact, clear, route
    parts = build_document(BuildRequest(product=BAVARIA, seed=41)).placements
    fabric = [p for p in parts if p.position[2]>150.4]
    tags = {'vessel','echo_step','orchestra','echo_shell','pipe_rank'}
    keys = [p for p in fabric if p.parameters.get('echo') and p.parameters.get('keystone')]
    assert len(keys)==269 and len(fabric)>10000
    relevant = keys+[p for p in fabric if p.parameters.keys() & tags]
    assert intact(relevant)
    boxes = [Bounds.of(p) for p in parts if p.position[2]>148 and p.position[1]>25]
    paths = list(route())
    assert len(paths)==157 and clear(boxes)
    for lost in keys:
        assert not intact(p for p in relevant if p is not lost)
    for tag in tags:
        value = next(p.parameters[tag] for p in relevant if tag in p.parameters)
        assert not intact(p for p in relevant if p.parameters.get(tag)!=value)
    for i in (0,12,42,43,55,75,76,77,89,119,120,132,152,153,154,155,156):
        assert not clear(boxes+[paths[i]])
    for i in (12,43,55,75,89,132,154,155,156):
        foot = paths[i]
        assert not clear([b for b in boxes if abs(b.high[1]-foot.low[1])>1e-5
                          or b.overlap(foot,2)<.01 or b.overlap(foot,0)<.01])


def test_undine_damage():
    from core.architecture.undine import intact, clear, route
    parts = build_document(BuildRequest(product=BAVARIA, seed=41)).placements
    fabric = [p for p in parts if p.position[2]>191.4]
    tags = {'font_stone','royal_step','weir','pool_rise','bath_vault'}
    keys = [p for p in fabric if p.parameters.get('undine') and p.parameters.get('keystone')]
    assert len(keys)==377 and len(fabric)>10000
    relevant = keys+[p for p in fabric if p.parameters.keys() & tags]
    assert intact(relevant)
    boxes = [Bounds.of(p) for p in parts if p.position[2]>187 and p.position[1]>25]
    paths = list(route())
    assert len(paths)==173 and clear(boxes)
    for lost in keys:
        assert not intact(p for p in relevant if p is not lost)
    for tag in tags:
        value = next(p.parameters[tag] for p in relevant if tag in p.parameters)
        assert not intact(p for p in relevant if p.parameters.get(tag)!=value)
    for i in (0,3,38,39,74,75,76,78,79,81,84,86,109,145,161,167,170,172):
        assert not clear(boxes+[paths[i]])
    for i in (3,38,75,78,81,109,145,161,170,172):
        foot = paths[i]
        assert not clear([b for b in boxes if abs(b.high[1]-foot.low[1])>1e-5
                          or b.overlap(foot,2)<.01 or b.overlap(foot,0)<.01])


def test_bergkristall_damage():
    from core.architecture.bergkristall import intact, clear, route
    parts = build_document(BuildRequest(product=BAVARIA, seed=41)).placements
    fabric = [p for p in parts if p.position[2]>252]
    tags = {'orange','crystal_shell','loge','dripstone','split_rise'}
    keys = [p for p in fabric if p.parameters.get('crystal') and p.parameters.get('keystone')]
    assert len(keys)==162 and len(fabric)>10000
    relevant = keys+[p for p in fabric if p.parameters.keys() & tags]
    assert intact(relevant)
    boxes = [Bounds.of(p) for p in parts if p.position[2]>247 and p.position[1]>14]
    paths = list(route())
    assert len(paths)==232 and clear(boxes)
    singles = keys+[p for p in relevant if 'crystal_shell' in p.parameters or 'dripstone' in p.parameters]
    for lost in singles:
        assert not intact(p for p in relevant if p is not lost)
    for tag in ('split_rise','loge','orange'):
        value = next(p.parameters[tag] for p in relevant if tag in p.parameters)
        assert not intact(p for p in relevant if p.parameters.get(tag)!=value)
    for i in (0,1,3,43,46,107,108,110,151,174,211,216,217,220,223,224,225,227,231):
        assert not clear(boxes+[paths[i]])
    for i in (1,43,107,110,151,211,217,224,231):
        foot = paths[i]
        assert not clear([b for b in boxes if abs(b.high[1]-foot.low[1])>1e-5
                          or b.overlap(foot,2)<.01 or b.overlap(foot,0)<.01])


def test_minnesang_damage():
    from core.architecture.minnesang import intact, clear, route
    parts = build_document(BuildRequest(product=BAVARIA, seed=41)).placements
    fabric = [p for p in parts if p.position[2]>296]
    tags = {'song_shell','song_step','chorister','song_pipe'}
    keys = [p for p in fabric if p.parameters.get('minnesang') and p.parameters.get('keystone')]
    assert len(keys)==206 and len(fabric)>10000
    relevant = keys+[p for p in fabric if p.parameters.keys() & tags]
    assert intact(relevant)
    boxes = [Bounds.of(p) for p in parts if p.position[2]>292]
    paths = list(route())
    assert len(paths)==95 and clear(boxes)
    for lost in relevant:
        assert not intact(p for p in relevant if p is not lost)
    for foot in paths[::6]:
        assert not clear(boxes+[foot])
        assert not clear([b for b in boxes if abs(b.high[1]-foot.low[1])>1e-5
                          or b.overlap(foot,2)<.01 or b.overlap(foot,0)<.01])


def test_palmenhof_damage():
    from core.architecture.palmenhof import intact, clear, route, signature
    parts = build_document(BuildRequest(product=BAVARIA,seed=41)).placements
    groups = {}
    for p in parts:
        key = signature(p)
        if key:
            groups.setdefault(key,[]).append(p)
    assert intact(parts), {tag:sum(k==tag for k,v in groups) for tag,v in groups}
    assert sum(p.position[2]<-24 and p.position[0]<-49 for p in parts)>10000
    boxes = [Bounds.of(p) for p in parts if p.position[0]<-48 and p.position[1]>31 and p.position[2]<3]
    paths = list(route())
    assert clear(boxes)
    for tag in {k for k,v in groups}:
        for lost in [key for key in groups if key[0]==tag][::7]:
            assert not intact(p for key,g in groups.items() if key!=lost for p in g)
    for foot in paths[::8]:
        assert not clear(boxes+[foot])
        assert not clear([b for b in boxes if abs(b.high[1]-foot.low[1])>1e-5
                          or b.overlap(foot,2)<.01 or b.overlap(foot,0)<.01])


def test_festspiel_damage():
    from core.architecture.festspiel import intact, clear, route, signature, COUNTS
    parts = build_document(BuildRequest(product=BAVARIA,seed=41)).placements
    groups = {}
    for p in parts:
        key = signature(p)
        if key:
            groups.setdefault(key,[]).append(p)
    assert intact(parts), {tag:sum(k==tag for k,v in groups) for tag in COUNTS}
    assert sum(-34<p.position[0]<-5 and p.position[2]<-30 for p in parts)>10000
    boxes = [Bounds.of(p) for p in parts if -35<p.position[0]<-4 and p.position[1]>31 and p.position[2]<0]
    paths = list(route())
    for foot in paths:
        assert not any(b.intersects(foot) for b in boxes), (foot,[b for b in boxes if b.intersects(foot)][:2])
    assert len(paths)==46 and clear(boxes)
    sample = {k:g[0] for k,g in groups.items()}
    for key in groups:
        if key[0] in ('fest_shell','fest_seat') and key[1][-1]!=1:
            continue
        assert not intact(p for k,p in sample.items() if k!=key)
    for foot in paths:
        assert not clear(boxes+[foot])
    for foot in paths[:6]:
        assert not clear([b for b in boxes if abs(b.high[1]-foot.low[1])>1e-5
                          or b.overlap(foot,2)<.01 or b.overlap(foot,0)<.01])


def test_beize_damage():
    from collections import Counter
    from core.architecture.beize import intact, clear, route, signature, COUNTS
    parts = build_document(BuildRequest(product=BAVARIA,seed=41)).placements
    sample = {signature(p):p for p in parts}
    sample.pop(None)
    assert Counter(k for k,v in sample)==COUNTS
    assert intact(parts)
    assert sum(p.position[2]<-88 and -56<p.position[0]<-20 for p in parts)>10000
    boxes = [Bounds.of(p) for p in parts if -57<p.position[0]<-19 and p.position[1]>20 and p.position[2]<0]
    paths = list(route())
    for f in paths:
        assert not any(b.intersects(f) for b in boxes), (f,[b for b in boxes if b.intersects(f)][:2])
    assert len(paths)==75 and clear(boxes)
    for key in sample:
        assert not intact(p for k,p in sample.items() if k!=key)
    for f in paths[::5]:
        assert not clear(boxes+[f])
        assert not clear([b for b in boxes if abs(b.high[1]-f.low[1])>1e-5
                          or b.overlap(f,2)<.01 or b.overlap(f,0)<.01])


def test_victoria_damage():
    from collections import Counter
    from core.architecture.victoria import intact, clear, route, signature, COUNTS
    parts = build_document(BuildRequest(product=BAVARIA,seed=41)).placements
    sample = {signature(p):p for p in parts}
    sample.pop(None)
    assert Counter(k for k,v in sample)==COUNTS
    assert intact(parts)
    assert sum(p.position[2]<-84 and -81<p.position[0]<-57 for p in parts)>10000
    boxes = [Bounds.of(p) for p in parts if -82<p.position[0]<-56 and p.position[1]>20 and p.position[2]<0]
    paths = list(route())
    for f in paths:
        assert not any(b.intersects(f) for b in boxes), (f,[b for b in boxes if b.intersects(f)][:2])
    assert len(paths)==50 and clear(boxes)
    for key in sample:
        assert not intact(p for k,p in sample.items() if k!=key)
    for f in paths[::4]:
        assert not clear(boxes+[f])
        assert not clear([b for b in boxes if abs(b.high[1]-f.low[1])>1e-5
                          or b.overlap(f,2)<.01 or b.overlap(f,0)<.01])


def test_logen_damage():
    from collections import Counter
    from core.architecture.logen import mark, intact, routes, faults, COUNTS, AXIS
    parts = build_document(BuildRequest(product=BAVARIA,seed=41)).placements
    site = [p for p in parts if AXIS+9<p.position[0]<AXIS+33 and -59<p.position[2]<-29]
    assert sum(p.position[0]>AXIS+14 for p in site)>10000
    sample = {mark(p):p for p in site if mark(p)}
    assert Counter(k for k,v in sample)==COUNTS and intact(site)
    boxes = list(map(Bounds.of,site))
    bad = list(faults(boxes))
    assert not bad, [(f,[b for b in boxes if b.intersects(f)][:2]) for f in bad[:4]]
    for lost in sample:
        assert not intact(p for k,p in sample.items() if k!=lost)
    lanes = list(routes())
    assert len(lanes)==100 and list(faults(boxes+lanes))==lanes
    for f in lanes[::9]+lanes[-5:]:
        bed = next(b for b in boxes if abs(b.high[1]-f.low[1])<1e-5 and
                   b.overlap(f,0)>.04 and b.overlap(f,2)>.04)
        assert f in faults(b for b in boxes if b is not bed)


def test_sternwarte_damage():
    from collections import Counter
    from core.architecture.sternwarte import mark, intact, routes, faults, COUNTS
    parts = build_document(BuildRequest(product=BAVARIA,seed=41)).placements
    site = [p for p in parts if p.position[2]<-154]
    assert sum(p.position[2]<-156 for p in site)>10000
    sample = {mark(p):p for p in site if mark(p)}
    assert Counter(k for k,v in sample)==COUNTS and intact(site)
    boxes = list(map(Bounds.of,site))
    bad = list(faults(boxes))
    assert not bad, [(f,[b for b in boxes if b.intersects(f)][:2]) for f in bad[:4]]
    for lost in sample:
        assert not intact(p for k,p in sample.items() if k!=lost)
    lanes = list(routes())
    assert len(lanes)==72 and list(faults(boxes+lanes))==lanes
    for f in lanes[7:67]:
        bed = next(b for b in boxes if abs(b.high[1]-f.low[1])<1e-5 and
                   b.overlap(f,0)>.04 and b.overlap(f,2)>.04)
        assert next(faults(b for b in boxes if b is not bed))==f
