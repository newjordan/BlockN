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


def test_muenzhaus_damage():
    from core.architecture import muenzhaus as mint
    parts = build_document(BuildRequest(product=EIFEL, seed=41)).placements
    boxes = [Bounds.of(p) for p in parts]
    assert not list(mint.faults(boxes))
    stones = [p for p in parts if mint.signature(p)]
    assert len(stones)==444 and mint.intact(stones)
    for i in range(len(stones)):
        assert not mint.intact(stones[:i]+stones[i+1:])
    for s in mint.SIDES:
        for i in (0,19,39):
            assert f'rise:{s}:{i}' in mint.faults([b for p,b in zip(parts,boxes)
                                                    if p.parameters.get('assay') != (s,i,1)])
    for x,y,z in [(x,13,0) for x in (-12,-7,1,9,13,27)]+[
            (x,y,s*z) for s in mint.SIDES for x,y,z in [(16,13,6),(17,13,10),(24,17,10),
                                                         (30,20,9),(22,20,7.5),(26,13,3)]]:
        z += mint.AXIS
        assert list(mint.faults(boxes+[Bounds((x,y,z),(x+.2,y+.2,z+.2))]))


def test_weinhaus_damage():
    from core.architecture import weinhaus as wine
    parts = build_document(BuildRequest(product=EIFEL, seed=41)).placements
    boxes = [Bounds.of(p) for p in parts]
    assert not list(wine.faults(boxes))
    stones = [p for p in parts if wine.signature(p)]
    assert len(stones) == 1586 and wine.intact(stones)
    for i in range(len(stones)):
        assert not wine.intact(stones[:i]+stones[i+1:])
    for s in wine.SIDES:
        for i in (0, 17, 33):
            damaged = [b for p,b in zip(parts,boxes) if wine.signature(p) != ('step',s,i)]
            assert f'step:{s}:{i}' in wine.faults(damaged)
        beds = [Bounds.of(p) for p in stones if wine.signature(p)[0]=='chute'
                and wine.signature(p)[1]==s and wine.signature(p)[3]==0]
        assert len(beds)==16
        for a,b in zip(beds,beds[1:]):
            assert abs(a.high[0]-b.low[0]) < 1e-5
            assert abs(a.high[1]-b.high[1]-.7) < 1e-5
    for x,y,z in [(x,13,0) for x in (38,44,54,59,72,82)]+[
            (x,y+3*s,s*z) for s in wine.SIDES for x,y,z in
            [(62,10,6),(63,10,9),(68,7,9),(76,4,9),(82.5,4,5),(70,4,0)]]:
        z += wine.AXIS
        assert list(wine.faults(boxes+[Bounds((x,y,z),(x+.2,y+.2,z+.2))]))


def test_federspiel_damage():
    from dataclasses import replace
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.federspiel import route, mark, intact
    from core.architecture.stone_routes import blocked

    doc = build_document(BuildRequest(product=EIFEL,seed=41))
    site = [p for p in doc.placements if p.position[0]>80]
    stones = [p for p in site if mark(p)]
    assert len(site)>10000 and len(stones)==343 and intact(stones)
    for lost in stones:
        assert not intact(p for p in stones if p is not lost)
    blocks = compile_document(replace(doc,placements=site)).scene.blocks
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    points = list(route())
    assert not list(blocked(tri,points))
    for x,z,y in points[::38]:
        plug = box(extents=[.2,.2,.2]).apply_translation([x,y+1,z])
        assert list(blocked(np.concatenate((tri,plug.triangles)),[(x,z,y)]))
    ids = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for tag in [('step',s,i) for s in (-1,1) for i in (0,13,26)]+[('vice',i) for i in (0,40,80)]:
        index = next(i for i,b in enumerate(blocks) if b.parameters.get('falcon')==tag)
        assert next(blocked(tri[ids!=index],points),None),tag


def test_schatz_damage():
    from dataclasses import replace
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.schatz import route, mark, intact
    from core.architecture.stone_routes import blocked

    doc = build_document(BuildRequest(product=EIFEL,seed=41))
    site = [p for p in doc.placements if p.position[0]>131]
    stones = [p for p in site if mark(p)]
    assert len(site)>10000 and len(stones)==397 and intact(stones)
    for lost in stones:
        assert not intact(p for p in stones if p is not lost)
    blocks = compile_document(replace(doc,placements=site)).scene.blocks
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    points = list(route())
    assert not list(blocked(tri,points))
    for x,z,y in points[::38]:
        plug = box(extents=[.2,.2,.2]).apply_translation([x,y+1,z])
        assert list(blocked(np.concatenate((tri,plug.triangles)),[(x,z,y)]))
    ids = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for tag in [('step',s,i) for s in (1,2) for i in (0,17,33)]:
        index = next(i for i,b in enumerate(blocks) if b.parameters.get('hoist')==tag)
        assert next(blocked(tri[ids!=index],points),None),tag


def test_zeughaus_damage():
    from dataclasses import replace
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.zeughaus import route, mark, intact
    from core.architecture.stone_routes import blocked

    doc = build_document(BuildRequest(product=EIFEL,seed=41))
    site = [p for p in doc.placements if p.position[0]>171]
    stones = [p for p in site if mark(p)]
    assert len(site)>10000 and len(stones)==1206 and intact(stones)
    for lost in stones:
        assert not intact(p for p in stones if p is not lost)
    blocks = compile_document(replace(doc,placements=site)).scene.blocks
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    points = list(route())
    assert not list(blocked(tri,points))
    for x,z,y in points[::38]:
        plug = box(extents=[.2,.2,.2]).apply_translation([x,y+1,z])
        assert list(blocked(np.concatenate((tri,plug.triangles)),[(x,z,y)]))
    ids = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for tag in [('step',s,i) for s in (-1,1) for i in (0,19,39)]:
        index = next(i for i,b in enumerate(blocks) if b.parameters.get('proof')==tag)
        assert next(blocked(tri[ids!=index],points),None),tag


def test_thalermill_damage():
    from dataclasses import replace
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.thalermill import route, mark, intact
    from core.architecture.stone_routes import blocked
    from core.architecture import zeughaus

    doc = build_document(BuildRequest(product=EIFEL,seed=41))
    assert zeughaus.intact(doc.placements)
    site = [p for p in doc.placements if p.position[0]>236]
    stones = [p for p in site if mark(p)]
    assert len(site)>10000 and len(stones)==2922 and intact(stones)
    for lost in stones:
        assert not intact(p for p in stones if p is not lost)
    blocks = compile_document(replace(doc,placements=site)).scene.blocks
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    points = list(route())
    assert not list(blocked(tri,points))
    for x,z,y in points[::20]:
        plug = box(extents=[.2,.2,.2]).apply_translation([x,y+1,z])
        assert list(blocked(np.concatenate((tri,plug.triangles)),[(x,z,y)]))
    ids = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for tag in [('step',s,i) for s in range(3) for i in (0,9,19)]:
        index = next(i for i,b in enumerate(blocks) if b.parameters.get('mill')==tag)
        assert next(blocked(tri[ids!=index],points),None),tag


def test_eidburg_damage():
    from dataclasses import replace
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.eidburg import route, mark, intact
    from core.architecture.stone_routes import blocked
    from core.architecture import thalermill

    doc = build_document(BuildRequest(product=EIFEL,seed=41))
    assert thalermill.intact(doc.placements)
    site = [p for p in doc.placements if p.position[0]>325]
    stones = [p for p in site if mark(p)]
    assert len(site)>10000 and len(stones)==2913 and intact(stones)
    for lost in stones:
        assert not intact(p for p in stones if p is not lost)
    blocks = compile_document(replace(doc,placements=site)).scene.blocks
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    points = list(route())
    assert not list(blocked(tri,points))
    for x,z,y in points[::32]:
        plug = box(extents=[.2,.2,.2]).apply_translation([x,y+1,z])
        assert list(blocked(np.concatenate((tri,plug.triangles)),[(x,z,y)]))
    ids = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for tag in [('flight',s,i) for s in range(3) for i in (0,19,39)]:
        index = next(i for i,b in enumerate(blocks) if b.parameters.get('regal')==tag)
        assert next(blocked(tri[ids!=index],points),None),tag


def test_gericht_damage():
    from dataclasses import replace
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.gericht import route, mark, intact
    from core.architecture.stone_routes import blocked
    from core.architecture import eidburg

    doc = build_document(BuildRequest(product=EIFEL,seed=41))
    assert eidburg.intact(doc.placements)
    site = [p for p in doc.placements if p.position[0]>401]
    stones = [p for p in site if mark(p)]
    assert len(site)>10000 and len(stones)==1141 and intact(stones)
    for lost in stones:
        assert not intact(p for p in stones if p is not lost)
    blocks = compile_document(replace(doc,placements=site)).scene.blocks
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    points = list(route())
    assert not list(blocked(tri,points))
    for x,z,y in points[::32]:
        plug = box(extents=[.2,.2,.2]).apply_translation([x,y+1,z])
        assert list(blocked(np.concatenate((tri,plug.triangles)),[(x,z,y)]))
    ids = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for tag in [('step',i) for i in (0,19,39,59)]:
        index = next(i for i,b in enumerate(blocks) if b.parameters.get('verdict')==tag)
        assert next(blocked(tri[ids!=index],points),None),tag


def test_lanzen_damage():
    from dataclasses import replace
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.lanzen import route, mark, intact
    from core.architecture.stone_routes import blocked
    from core.architecture import gericht

    doc = build_document(BuildRequest(product=EIFEL,seed=41))
    assert gericht.intact(doc.placements)
    site = [p for p in doc.placements if p.position[0]>450 and p.position[2]>78]
    stones = [p for p in site if mark(p)]
    assert len(site)>10000 and len(stones)==1356 and intact(stones)
    for lost in stones:
        assert not intact(p for p in stones if p is not lost)
    blocks = compile_document(replace(doc,placements=site)).scene.blocks
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    points = list(route())
    assert not list(blocked(tri,points))
    for x,z,y in points[::32]:
        plug = box(extents=[.2,.2,.2]).apply_translation([x,y+1,z])
        assert list(blocked(np.concatenate((tri,plug.triangles)),[(x,z,y)]))
    ids = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for tag in [('step',i,5,1) for i in range(6)] + [('rise',i,18) for i in range(3)]:
        index = next(i for i,b in enumerate(blocks) if b.parameters.get('arms')==tag)
        assert next(blocked(tri[ids!=index],points),None),tag


def test_kasse_damage():
    from dataclasses import replace
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.kasse import route, mark, intact
    from core.architecture.stone_routes import blocked
    from core.architecture import lanzen

    doc = build_document(BuildRequest(product=EIFEL,seed=41))
    assert lanzen.intact(doc.placements)
    site = [p for p in doc.placements if p.position[0]>464 and p.position[2]>100]
    stones = [p for p in site if mark(p)]
    assert sum(p.position[0]>472 for p in site)>10000 and intact(stones)
    for lost in stones:
        if mark(lost)[0]!='core':
            assert not intact(p for p in stones if p is not lost)
    # Only compile the circulation band; full roof and foundation are checked
    # by the GLB reload. Exclude entire members, never individual triangles.
    from core.architecture.grammar import Bounds
    band = [p for p in site if (b:=Bounds.of(p)).low[1]<25.3
            and b.high[1]>(1 if p.position[0]>580 else 19)]
    blocks = compile_document(replace(doc,placements=band)).scene.blocks
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    points = list(route())
    assert not list(blocked(tri,points))
    for x,z,y in points[::32]:
        plug = box(extents=[.2,.2,.2]).apply_translation([x,y+1,z])
        assert list(blocked(np.concatenate((tri,plug.triangles)),[(x,z,y)]))
    ids = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for k in range(3):
        for tag in [('step',k,5,1),('turn',k,44)]:
            index = next(i for i,b in enumerate(blocks) if b.parameters.get('audit')==tag)
            assert next(blocked(tri[ids!=index],points),None),tag


def test_schoeffen_damage():
    from dataclasses import replace
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.schoeffen import route, mark, intact
    from core.architecture.stone_routes import blocked
    from core.architecture import kasse

    doc = build_document(BuildRequest(product=EIFEL,seed=41))
    assert kasse.intact(doc.placements)
    site = [p for p in doc.placements if p.position[0]>596 and p.position[2]>98]
    stones = [p for p in site if mark(p)]
    assert len(site)>10000
    from collections import Counter
    assert intact(stones), Counter(mark(p)[0] for p in stones)
    for lost in stones:
        assert not intact(p for p in stones if p is not lost)
    from core.architecture.grammar import Bounds
    band = [p for p in site if (b:=Bounds.of(p)).low[1]<27.5
            and b.high[1]>15.5]
    blocks = compile_document(replace(doc,placements=band)).scene.blocks
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    points = list(route())
    assert not list(blocked(tri,points))
    for x,z,y in points[::16]:
        plug = box(extents=[.2,.2,.2]).apply_translation([x,y+1,z])
        assert list(blocked(np.concatenate((tri,plug.triangles)),[(x,z,y)]))
    ids = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for tag in [('descent',i,1) for i in (1,20,39)] + [('tier',8+18*k,7) for k in range(4)]:
        index = next(i for i,b in enumerate(blocks) if b.parameters.get('inquest')==tag)
        assert next(blocked(tri[ids!=index],points),None),tag


def test_herdburg_damage():
    from dataclasses import replace
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.herdburg import route, mark, intact
    from core.architecture.stone_routes import blocked
    from core.architecture import schoeffen

    doc = build_document(BuildRequest(product=EIFEL,seed=41))
    assert schoeffen.intact(doc.placements)
    site = [p for p in doc.placements if p.position[0]>644 and p.position[2]>134]
    assert sum(p.position[0]>665 for p in site)>10000
    fabric = [p for p in site if mark(p)]
    assert intact(fabric)
    for lost in fabric:
        assert not intact(p for p in fabric if p is not lost)
    band = [p for p in site if (b:=Bounds.of(p)).low[1]<35 and b.high[1]>23]
    blocks = compile_document(replace(doc,placements=band)).scene.blocks
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    points = list(route())
    assert not list(blocked(tri,points))
    ids = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    lo,hi = tri.min(1),tri.max(1)
    for x,z,y in points:
        near = (lo[:,0]<=x+.01)&(hi[:,0]>=x-.01)&(lo[:,2]<=z+.01)&(hi[:,2]>=z-.01)
        plug = box(extents=[.2,.2,.2]).apply_translation([x,y+1,z])
        assert list(blocked(np.concatenate((tri[near],plug.triangles)),[(x,z,y)]))
        if 652<x<672 and z>140:
            index = next(i for i in np.unique(ids[near]) if blocks[i].parameters.get('service'))
            assert list(blocked(tri[near & (ids!=index)],[(x,z,y)]))
