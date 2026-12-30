from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear, complete_conch


def test_triconch():
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={'triconch': True})
    result = build(request)
    c = Church(request)
    c.plan()
    for side in (-1, 1):
        shell = [p for p in result.document.placements if p.role == 'conch' and p.parameters.get('choir') == side]
        assert complete_conch(shell)
        for i in (0, len(shell)//2, len(shell)-1):
            assert not complete_conch(shell[:i]+shell[i+1:])
    boxes = [b.mesh.bounds for b in result.scene.blocks]
    assert len(boxes) >= 10000 and choir_clear(c, boxes)
    z = -(c.z0 - c.narthex - c.outer + c.z1 + c.rb) / 2
    for side in (-1, 1):
        x = side*(c.W/2 - c.t)
        assert not choir_clear(c, [*boxes, [[x, .3, z], [x+.3, 2, z+.3]]])
    assert result.quality.status == 'pass'


def test_baptistery_damage():
    from core.architecture.baptistery import faults, plan
    from core.architecture.byzantine import rule_checks

    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16,
                           parameters={'triconch': True, 'baptistery': True})
    result = build(request)
    assert result.quality.status == 'pass'
    c = Church(request)
    c.plan()
    doc = result.document
    boxes = [b.mesh.bounds for b in result.scene.blocks]
    assert len(boxes) > 10000 and not list(faults(c, boxes))
    z, west = plan(c)
    z -= (west+c.z1+c.rb)/2
    for offset in (-7.5, -5, -2, 0, 2, 5, 7.5, 16, 23.5):
        obstacle = [[-.2, .3, z+offset], [.2, 2.5, z+offset+.2]]
        assert list(faults(c, [*boxes, obstacle]))
    for part in ('step', 'approach', 'shell', 'bed', 'key'):
        def matches(p):
            if part == 'key':
                return p.parameters.get('opening_id') == 'walk.1.2' and p.parameters.get('keystone')
            return p.parameters.get('font') == part and (part != 'bed' or abs(p.position[2]-z) < .7)
        i = next(i for i, p in enumerate(doc.placements) if matches(p))
        missing = doc.placements.pop(i)
        assert not next(ok for code, ok, *_ in rule_checks(doc, c.form) if code == 'baptistery'), part
        doc.placements.insert(i, missing)


def test_harbour_damage():
    from core.architecture.harbour import faults
    from core.architecture.byzantine import rule_checks

    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16,
                           parameters={'triconch': True, 'harbour': True})
    result = build(request)
    assert result.quality.status == 'pass'
    c = Church(request)
    c.plan()
    doc = result.document
    boxes = [b.mesh.bounds for b in result.scene.blocks]
    assert len(boxes) > 10000 and not list(faults(c, boxes))
    z = (c.z0-c.narthex-c.outer-c.z1-c.rb)/2
    for x,y,v in [(0,1,-36),(0,4,-9.5),(-6,4,-35),(6,4,-22),(0,3,-14),(0,3,-5)]:
        assert list(faults(c, [*boxes, [[x,y,z+v],[x+.3,y+.5,z+v+.2]]]))
    for name in ('chain.3','guard.-1.2','walk.1.-1.5','rise','walk'):
        def target(p):
            if '.' in name:
                return p.parameters.get('opening_id') == 'port.'+name and p.parameters.get('keystone')
            return p.role == 'floor' and p.parameters.get('port') == name and abs(p.position[0]) % 6 in (.5,5.5)
        i = next(i for i,p in enumerate(doc.placements) if target(p))
        missing = doc.placements.pop(i)
        assert not next(ok for code,ok,*_ in rule_checks(doc,c.form) if code == 'harbour'), name
        doc.placements.insert(i,missing)


def test_tribune_damage():
    import numpy as np
    from core.architecture.tribune import faults, graded
    from core.architecture.byzantine import rule_checks

    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16,
                           parameters={'triconch': True, 'tribune': True})
    result = build(request)
    assert result.quality.status == 'pass'
    c = Church(request)
    c.plan()
    doc = result.document
    boxes = [b.mesh.bounds for b in result.scene.blocks]
    assert len(boxes) > 10000 and not list(faults(c, boxes))
    triangles = np.concatenate([b.mesh.triangles for b in result.scene.blocks])
    assert graded(c, triangles)
    z = (c.z0-c.narthex-c.outer-c.z1-c.rb)/2
    mid = triangles.mean(axis=1)
    assert not graded(c, triangles[abs(mid[:,2]-z+15)>1])
    for x,y,v in [(0,1,-30),(-4,2,-15),(-8,4,-15),(-12,6,-15),(-6,7,-30),(0,7,-37)]:
        assert list(faults(c, [*boxes, [[x,y,z+v],[x+.3,y+.5,z+v+.2]]]))
    for part in ('ramp','barrel','grille','shell','cap','loge.base.1.3','loge.screen.2.1'):
        def matches(p):
            if part.startswith('loge.'):
                return p.parameters.get('opening_id') == part and p.parameters.get('keystone')
            return p.parameters.get('tribune') == part
        i = next(i for i,p in enumerate(doc.placements) if matches(p))
        missing = doc.placements.pop(i)
        assert not next(ok for code,ok,*_ in rule_checks(doc,c.form) if code == 'tribune'), part
        doc.placements.insert(i,missing)


def test_granary_damage():
    from core.architecture.granary import faults, BINS
    from core.architecture.byzantine import rule_checks

    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16,
                           parameters={'triconch': True, 'harbour': True, 'granary': True})
    result = build(request)
    assert result.quality.status == 'pass'
    c = Church(request)
    c.plan()
    doc = result.document
    boxes = [b.mesh.bounds for b in result.scene.blocks]
    assert len(boxes) > 30000 and not list(faults(c, boxes))
    z = (c.z0-c.narthex-c.outer-c.z1-c.rb)/2
    obstacles = [(10,4,-17),(17,7,-10),(23,10,-21),(14,10,-27),(19,4,-23.3)]
    for x,y,v in obstacles + [(20.4,8,v) for v in BINS]:
        assert list(faults(c,[*boxes, [[x,y,z+v],[x+.2,y+.2,z+v+.2]]]))
    keys = [p for p in doc.placements if p.parameters.get('keystone')
            and str(p.parameters.get('opening_id')).startswith('sitos.')]
    assert len(keys) == 111
    for name in ('port.0.1','cross.2.-1','bin.3.9','scale.13.3.4','rise','balance','pan'):
        def target(p):
            if '.' in name:
                return p.parameters.get('opening_id') == 'sitos.'+name and p.parameters.get('keystone')
            return p.parameters.get('store') == name
        i = next(i for i,p in enumerate(doc.placements) if target(p))
        missing = doc.placements.pop(i)
        assert not next(ok for code,ok,*_ in rule_checks(doc,c.form) if code == 'granary'), name
        doc.placements.insert(i,missing)


def test_neorion_damage():
    import numpy as np
    from core.architecture.neorion import faults, graded, intact
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16,
                           parameters={'triconch': True, 'harbour': True, 'neorion': True})
    result = build(request)
    c = Church(request)
    c.plan()
    boxes = [b.mesh.bounds for b in result.scene.blocks]
    assert len(boxes)>10000 and not list(faults(c,boxes)), list(faults(c,boxes))[:3]
    assert result.quality.status == 'pass', [q.code for q in result.quality.checks if q.status=='fail']
    tri = np.concatenate([b.mesh.triangles for b in result.scene.blocks])
    z = (c.z0-c.narthex-c.outer-c.z1-c.rb)/2
    assert graded(c,tri)
    assert not graded(c,tri[abs(tri[:,:,2].mean(1)-z+27)>1])
    for x,y,v in [(-28,4,-6),(-30.6,4,-2),(-13,4,-10),(-34,5,-47),(-22,5,-20),
                  (-38.6,5,-16),(-29.4,4,-34),(-26.6,5,-25),(-17.4,5,-48)]:
        assert list(faults(c,[*boxes,[[x,y,z+v],[x+.2,y+.2,z+v+.2]]]))
    parts = result.document.placements
    selected = {}
    for i,p in enumerate(parts):
        if p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('yard.'):
            selected[p.parameters['opening_id']] = i
        if p.parameters.get('dock') in ('slip','chain','guide','shell','spindle','flange','cap','bar'):
            selected[p.parameters['dock']] = i
    assert len(selected)==116
    for i in selected.values():
        removed = parts.pop(i)
        assert not intact(parts)
        parts.insert(i,removed)


def test_castellum_damage():
    import numpy as np
    from core.architecture.tria import X, centre, faults, intact, calibrated
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16,
                           parameters={'triconch': True, 'harbour': True, 'castellum': True})
    from core.architecture.byzantine import _lo, _hi
    from core.architecture.members import oversized
    c = Church(request)
    parts = c.compose().placements
    bad = oversized(parts)
    assert not bad, [(p.role,p.dimensions) for p in bad[:5]]
    boxes = np.array([(_lo(p),_hi(p)) for p in parts])
    assert len(boxes)>10000 and not list(faults(c,boxes)), list(faults(c,boxes))[:3]
    assert calibrated(c,boxes)
    z = centre(c)
    for u,y,v in [(29,4,14.4),(18,8.3,14.4),(0,12,14.4),(-7.5,12,9),(7.5,12,-5),
                  (0,12.5,-39),(3,12,4),(-3,13,9),(0,13,9),(3,13,9)]:
        point = np.array([X+u,y,z+v])
        assert next(faults(c,np.vstack((boxes,[[point,point+.15]]))),None)
    for a,w in [(-3,1),(0,1.5),(3,2)]:
        damaged = boxes.copy()
        jamb = (abs(damaged[:,0,0]-X-a-w/2)<1e-5)&(damaged[:,0,2]<z+9.5)&(damaged[:,1,2]>z+9.5)
        damaged[jamb,0,0] += .1
        assert not calibrated(c,damaged)
    selected = {}
    for i,p in enumerate(parts):
        if p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('tria.'):
            selected[p.parameters['opening_id']] = i
        if p.parameters.get('tank') in ('rise','hood','shell','lip','cap'):
            selected[p.parameters['tank']] = i
    assert len(selected)==157
    for i in selected.values():
        removed = parts.pop(i)
        assert not intact(parts)
        parts.insert(i,removed)


def test_meteora_damage():
    import numpy as np
    from core.architecture.byzantine import _lo, _hi
    from core.architecture.masonry import placement_is_masonry_cube, placement_is_oversized
    from core.architecture.meteora import DATUM, west, faults, intact
    from core.architecture.members import oversized
    c = Church(BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                            width=26, height=35, depth=40, bays=16,
                            parameters={'triconch': True, 'lavra': True}))
    parts = c.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in parts])
    assert not any(placement_is_masonry_cube(p) and placement_is_oversized(p) for p in parts)
    assert len(parts)>10000 and intact(parts)
    assert not oversized(parts)
    assert not list(faults(c,boxes)), list(faults(c,boxes))[:4]
    for x,y,v in [(0,-15,-30),(14,-10,-28),(0,-5,-26),(-14,1,-24),(0,1,-1),
                  (-12,1,-12),(12,1,-12),(0,-2,-12),(3,-7,-10),(-6,-7,-15),(6,-7,-8)]:
        p = np.array([x,y+DATUM,west(c)+v])
        assert next(faults(c,np.vstack((boxes,[[p,p+.1]]))),None)
    selected = {}
    for i,p in enumerate(parts):
        if p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('lavra.'):
            selected[p.parameters['opening_id']] = i
        if p.parameters.get('lavra') in ('step','lining'):
            selected[p.parameters['lavra']] = i
    assert len(selected)==140
    for i in selected.values():
        removed = parts.pop(i)
        assert not intact(parts)
        parts.insert(i,removed)


def test_pharos_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.masonry import placement_is_masonry_cube, placement_is_oversized
    from core.architecture.pharos import intact, faults, route
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,harbour=True,pharos=True)))
    doc = c.compose()
    parts = doc.placements
    assert len(parts)>10000 and intact(parts)
    assert not any(placement_is_masonry_cube(p) and placement_is_oversized(p) for p in parts)
    z = (c.z0-c.narthex-c.outer-c.z1-c.rb)/2-50
    blocks = compile_document(doc).scene.blocks
    tri = np.concatenate([b.mesh.triangles for b in blocks if b.mesh.bounds[0,2]<z+12])
    assert not list(faults(tri,z)), list(faults(tri,z))[:3]
    for x,v,y in list(route())[::44]+[(0,0,1),(2,0,34.5)]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+1,z+v])
        assert next(faults(np.concatenate([tri,obstruction.triangles]),z),None)
    selected = {}
    for i,p in enumerate(parts):
        if p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('pharos.'):
            selected[p.parameters['opening_id']] = i
        part = p.parameters.get('pharos')
        if part in ('grade','turn','step','rail','hood','basket','jar','summit'):
            selected[part,p.parameters.get('flight')] = i
    assert len(selected)==164
    for i in selected.values():
        removed = parts.pop(i)
        assert not intact(parts)
        parts.insert(i,removed)


def test_thermae_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.masonry import placement_is_masonry_cube, placement_is_oversized
    from core.architecture.thermae import intact, faults, route, origin
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,thermae=True)))
    doc = c.compose()
    parts = doc.placements
    assert len(parts)>10000 and intact(parts)
    assert not any(placement_is_masonry_cube(p) and placement_is_oversized(p) for p in parts)
    z = origin(c)
    blocks = compile_document(doc).scene.blocks
    tri = np.concatenate([b.mesh.triangles for b in blocks if b.mesh.bounds[0,2]<z+17])
    assert not list(faults(tri,z)), list(faults(tri,z))[:3]
    for x,v,y in list(route())[::52]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+1,z+v])
        assert next(faults(np.concatenate([tri,obstruction.triangles]),z),None)
    selected = {}
    for i,p in enumerate(parts):
        if p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('bath.'):
            selected[p.parameters['opening_id']] = i
        part = p.parameters.get('thermae')
        if part in ('pila','table','drum','cupola','eye','plunge','step','tank','walk','lip','basin','sole','drain','invert'):
            selected[part] = i
    assert len(selected)==84
    for i in selected.values():
        removed = parts.pop(i)
        assert not intact(parts)
        parts.insert(i,removed)


def test_horrea_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.masonry import placement_is_masonry_cube, placement_is_oversized
    from core.architecture.horrea import intact, faults, route, origin
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,horrea=True)))
    doc = c.compose()
    parts = doc.placements
    assert len(parts)>10000 and intact(parts)
    assert not any(placement_is_masonry_cube(p) and placement_is_oversized(p) for p in parts)
    z = origin(c)
    blocks = compile_document(doc).scene.blocks
    tri = np.concatenate([b.mesh.triangles for b in blocks if b.mesh.bounds[0,2]<z+17])
    assert not list(faults(tri,z)), list(faults(tri,z))[:3]
    from core.architecture.stone_routes import blocked
    for x,v,y in list(route())[::130]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+1,z+v])
        assert list(blocked(np.concatenate([tri,obstruction.triangles]),[(x,z+v,y)]))
    centers = tri.mean(1)
    selected = {}
    for i,p in enumerate(parts):
        data = p.parameters
        if data.get('keystone') and str(data.get('opening_id')).startswith('annona.'):
            selected[data['opening_id']] = i
        kind = data.get('horrea')
        if kind in ('grade','rail','walk','curb','shell','vent','hopper','outlet','drum'):
            selected[kind,data['silo']] = i
        if kind=='grade' and data['course']==2 and ('lost',data['silo']) not in selected:
            b = blocks[i]
            x,y,Z = b.mesh.vertices.mean(0)
            nearby = tri[(abs(centers[:,0]-x)<3)&(abs(centers[:,2]-Z)<3)]
            # One mid-flight loss per tower, checked against adjacent masonry.
            selected['lost',data['silo']] = i
            foot = x,Z,y+.16
            assert not list(blocked(nearby,[foot]))
            remaining = nearby[~(nearby[:,None]==b.mesh.triangles).all((2,3)).any(1)]
            assert list(blocked(remaining,[foot]))
    assert len(selected)==123
    for key,i in selected.items():
        removed = parts.pop(i)
        assert not intact(parts), key
        parts.insert(i,removed)


def test_sinai_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.sinai import faults, intact, route, west
    from core.architecture.stone_routes import blocked
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,sinai=True)))
    doc = c.compose()
    parts = doc.placements
    assert len(parts)>10000 and intact(parts)
    z = west(c)
    blocks = compile_document(doc).scene.blocks
    tri = np.concatenate([b.mesh.triangles for b in blocks if b.mesh.bounds[0,2]<z])
    assert not list(faults(tri,z))
    for x,v,y in list(route())[::25]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+1,z+v])
        assert list(blocked(np.concatenate([tri,obstruction.triangles]),[(x,z+v,y)]))
    keys = [p for p in parts if p.parameters.get('keystone') and
            str(p.parameters.get('opening_id')).startswith('sinai.')]
    assert len(keys)==142
    site = [p for p in parts if 'sinai' in p.parameters or
            str(p.parameters.get('opening_id')).startswith('sinai.')]
    assert len(site)>10000
    for p in keys:
        assert not intact(q for q in site if q is not p)
    for j in range(4):
        for kind in ('cap','drum','oculus'):
            lost = next(p for p in site if p.parameters.get('station')==j and p.parameters['sinai']==kind)
            assert not intact(q for q in site if q is not lost)
        for tag in [('step',j,19),('turn',j)]:
            assert not intact(p for p in site if p.parameters.get('sinai')!=tag)
            damaged = np.concatenate([b.mesh.triangles for b in blocks if b.mesh.bounds[0,2]<z
                                      and b.parameters.get('sinai')!=tag])
            assert next(faults(damaged,z),None),tag
    assert not intact(p for p in site if p.parameters.get('sinai')!=('invert',24))


def test_naumachia_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.naumachia import faults, intact, route
    from core.architecture.meteora import west
    from core.architecture.stone_routes import blocked
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,naumachia=True)))
    doc = c.compose()
    site = [p for p in doc.placements if 'games' in p.parameters]
    assert len(site)>10000 and intact(doc.placements)
    z = west(c)-36
    blocks = compile_document(doc).scene.blocks
    tri = np.concatenate([b.mesh.triangles for b in blocks if b.mesh.bounds[0,2]<z+36])
    assert not list(faults(tri,z))
    for x,v,y in list(route())[::72]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+1,z+v])
        assert list(blocked(np.concatenate([tri,obstruction.triangles]),[(x,z+v,y)]))
    critical = [p for p in doc.placements if p.parameters.get('games') in ('key','tread','loge','fall')
                or isinstance(p.parameters.get('games'),tuple) or p.parameters.get('sinai')=='cap'
                or str(p.parameters.get('opening_id')).startswith('games.') and p.parameters.get('keystone')]
    assert intact(critical)
    for lost in critical:
        if lost.parameters.get('games')=='key' or lost.parameters.get('sinai')=='cap' or lost.parameters.get('keystone'):
            assert not intact(p for p in critical if p is not lost)
    # Reuse the triangle soup; identify missing paving by its source block.
    labels = np.concatenate([np.full(len(b.mesh.faces),i) for i,b in enumerate(blocks)
                             if b.mesh.bounds[0,2]<z+36])
    points = list(route())
    for tag,index in ([(('rise',s,j),1228+92*k+j) for k,s in enumerate((-1,1)) for j in (5,32,56)]
                      + [('loge',-10),('tread',1290)]):
        assert not intact(p for p in critical if p.parameters.get('games')!=tag)
        kept = np.array([b.parameters.get('games')!=tag for b in blocks])
        x,v,y = points[index]
        assert list(blocked(tri[kept[labels]],[(x,z+v,y)])),tag
    for tag in ['fall']+[('invert',j) for j in range(8)]:
        assert not intact(p for p in critical if p.parameters.get('games')!=tag)


def test_halyke_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.halyke import faults, intact, route
    from core.architecture.meteora import west
    from core.architecture.stone_routes import blocked
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,halyke=True)))
    doc = c.compose()
    assert sum('salt' in p.parameters for p in doc.placements)>10000
    assert intact(doc.placements)
    z = west(c)
    blocks = [b for b in compile_document(doc).scene.blocks if b.mesh.bounds[0,2]<z]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(tri,z))
    assert not errors,errors[:3]
    for x,v,y in list(route())[::60]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+1,z+v])
        assert list(blocked(np.concatenate([tri,obstruction.triangles]),[(x,z+v,y)]))
    critical = [p for p in doc.placements if isinstance(p.parameters.get('salt'),tuple)
                or p.parameters.get('salt') in ('fall','spout') or p.parameters.get('sinai')=='cap'
                or p.parameters.get('keystone')]
    assert intact(critical)
    crowns = [p for p in critical if p.parameters.get('sinai')=='cap' or
              p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith(('halyke.','sinai.'))]
    assert len(crowns)==904
    for lost in crowns:
        assert not intact(p for p in critical if p is not lost)
    for tag in {p.parameters.get('salt') for p in critical}-{None,('bed',0),('bed',1),('bed',2)}:
        assert not intact(p for p in critical if p.parameters.get('salt')!=tag)
    labels = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for tag,x,v,y in [('market',0,-8,.4),('landing',18,-51,6.4),(('deck',3),0,-48.8,14.4),
                      (('watch',1,30),28.5,-29.2,6.6),(('rise',-1,1,4),-18,-33.8,3.4),
                      (('bed',2),18,-38,4.4),('return',28.5,-48,14.4),('apron',28.5,-8,.4)]:
        keep = np.array([b.parameters.get('salt')!=tag for b in blocks])
        assert list(blocked(tri[keep[labels]],[(x,z+v,y)])),tag


def test_hydraulis_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.hydraulis import faults, intact, route
    from core.architecture.meteora import west
    from core.architecture.stone_routes import blocked
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,hydraulis=True)))
    doc = c.compose()
    assert sum('organ' in p.parameters for p in doc.placements)>10000
    assert intact(doc.placements)
    z = west(c)
    blocks = [b for b in compile_document(doc).scene.blocks if b.mesh.bounds[0,2]<z]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(tri,z))
    assert not errors,errors[:3]
    for x,v,y in list(route())[::60]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+1,z+v])
        assert list(blocked(np.concatenate([tri,obstruction.triangles]),[(x,z+v,y)]))
    critical = [p for p in doc.placements if isinstance(p.parameters.get('organ'),tuple)
                or p.parameters.get('sinai')=='cap'
                or p.parameters.get('keystone')]
    assert intact(critical)
    crowns = [p for p in critical if p.parameters.get('sinai')=='cap' or
              p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith(('hydraulis.','sinai.'))]
    assert len(crowns)==344
    for lost in crowns:
        assert not intact(p for p in critical if p is not lost)
    for tag in {p.parameters.get('organ') for p in critical}-{None}:
        if tag[0] not in ('floor','bench'):
            assert not intact(p for p in critical if p.parameters.get('organ')!=tag)
    labels = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for tag,x,v,y in [('stage',0,-7,.4),('gate',0,-51,6.4),(('deck',3),0,-50.5,13.4),
                      (('watch',1,30),18.5,-34.2,6.6),(('step',1,4),0,-31.8,3.4),
                      (('floor',2),0,-38,4.4),('approach',18.5,-16,.4)]:
        keep = np.array([b.parameters.get('organ')!=tag for b in blocks])
        assert list(blocked(tri[keep[labels]],[(x,z+v,y)])),tag


def test_naustathmos_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.naustathmos import faults, intact, route
    from core.architecture.meteora import west
    from core.architecture.stone_routes import blocked
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,naustathmos=True)))
    doc = c.compose()
    assert sum('yard' in p.parameters for p in doc.placements)>10000
    assert intact(doc.placements)
    z = west(c)
    blocks = [b for b in compile_document(doc).scene.blocks if b.mesh.bounds[0,2]<z]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(tri,z))
    assert not errors,errors[:3]
    for x,v,y in list(route())[::60]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+1,z+v])
        assert list(blocked(np.concatenate([tri,obstruction.triangles]),[(x,z+v,y)]))
    critical = [p for p in doc.placements if isinstance(p.parameters.get('yard'),tuple)
                or p.parameters.get('sinai')=='cap'
                or p.parameters.get('keystone')]
    assert intact(critical)
    crowns = [p for p in critical if p.parameters.get('sinai')=='cap' or
              p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith(('naustathmos.','sinai.'))]
    assert len(crowns)==319
    for lost in crowns:
        assert not intact(p for p in critical if p is not lost)
    for tag in {p.parameters.get('yard') for p in critical}-{None}:
        assert not intact(p for p in critical if p.parameters.get('yard')!=tag)
    labels = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for tag,x,v,y in [('mole',0,-12,4.4),('deck',0,-55,12.4),(('sole',0),1.6,-35,.4),
                      (('watch',1,30),28,-48.2,10.6),(('down',16,4),17.6,-15.8,3.6),
                      (('rise',5),0,-4.2,1.6),('bank',28,-16,4.4)]:
        keep = np.array([b.parameters.get('yard')!=tag for b in blocks])
        assert list(blocked(tri[keep[labels]],[(x,z+v,y)])),tag


def test_gnapheion_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.gnapheion import faults, intact, route
    from core.architecture.meteora import west
    from core.architecture.stone_routes import blocked
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,gnapheion=True)))
    doc = c.compose()
    assert sum('fuller' in p.parameters for p in doc.placements)>10000
    assert intact(doc.placements)
    z = west(c)
    blocks = [b for b in compile_document(doc).scene.blocks if b.mesh.bounds[0,2]<z]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(tri,z))
    assert not errors,errors[:3]
    for x,v,y in list(route())[::60]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+1,z+v])
        assert list(blocked(np.concatenate([tri,obstruction.triangles]),[(x,z+v,y)]))
    from core.architecture.gnapheion import required
    groups = {}
    for p in doc.placements:
        d = p.parameters
        tag = d.get('fuller')
        if isinstance(tag,tuple):
            groups.setdefault(tag,p)
        if d.get('sinai')=='cap' or d.get('keystone') and str(d.get('opening_id')).startswith(('gnapheion.','sinai.')):
            groups[p.id] = p
    assert len(groups)==900+len(list(required()))
    assert intact(groups.values())
    for lost in groups:
        assert not intact(p for tag,p in groups.items() if tag!=lost)
    labels = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for tag,x,v,y in [('court',0,-8,.4),('deck',0,-70,16.4),(('shop',1,1),5,-29,4.4),
                      (('rise',2,-1,5),-11,-45.65,9.6),(('landing',0,1),11,-22,4.4)]:
        keep = np.array([b.parameters.get('fuller')!=tag for b in blocks])
        assert list(blocked(tri[keep[labels]],[(x,z+v,y)])),tag


def test_prokonnesos_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.prokonnesos import faults, intact, route
    from core.architecture.meteora import west
    from core.architecture.stone_routes import blocked
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,prokonnesos=True)))
    doc = c.compose()
    assert sum('marble' in p.parameters for p in doc.placements)>10000
    assert intact(doc.placements)
    z = west(c)
    blocks = [b for b in compile_document(doc).scene.blocks if b.mesh.bounds[0,2]<z]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(tri,z))
    assert not errors,errors[:3]
    for x,v,y in list(route())[::60]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+1,z+v])
        assert list(blocked(np.concatenate([tri,obstruction.triangles]),[(x,z+v,y)]))
    from core.architecture.prokonnesos import required
    groups = {}
    for p in doc.placements:
        d = p.parameters
        tag = d.get('marble')
        if isinstance(tag,tuple):
            groups.setdefault(tag,p)
        if d.get('sinai')=='cap' or d.get('keystone') and str(d.get('opening_id')).startswith(('port.','sinai.')):
            groups[p.id] = p
    assert len(groups)==932+len(list(required()))
    assert intact(groups.values())
    for lost in groups:
        assert not intact(p for tag,p in groups.items() if tag!=lost)
    labels = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for tag,x,v,y in [('court',0,-8,.4),('deck',0,-70,12.4),('quay',37,-18,.4),
                      (('shop',1,1),5,-43,4.4),(('step',-1,2,5),-11,-61.65,9.6),
                      (('landing',1,0),11,-36,4.4)]:
        keep = np.array([b.parameters.get('marble')!=tag for b in blocks])
        assert list(blocked(tri[keep[labels]],[(x,z+v,y)])),tag


def test_hyalos_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.hyalos import faults, intact, route
    from core.architecture.meteora import west
    from core.architecture.stone_routes import blocked
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,hyalos=True)))
    doc = c.compose()
    assert sum('glass' in p.parameters for p in doc.placements)>10000
    assert intact(doc.placements)
    z = west(c)
    blocks = [b for b in compile_document(doc).scene.blocks if b.mesh.bounds[0,2]<z]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(tri,z))
    assert not errors,errors[:3]
    for x,v,y in list(route())[::60]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+1,z+v])
        assert list(blocked(np.concatenate([tri,obstruction.triangles]),[(x,z+v,y)]))
    from core.architecture.hyalos import signature
    groups = {}
    for p in doc.placements:
        key = signature(p)
        if key is not None:
            groups.setdefault(key,[]).append(p)
    keys = [k for k in groups if isinstance(k,str) and k.startswith(('glass.','sinai.'))]
    assert len(keys)==190
    for key in keys + [('cap',i) for i in range(9)] + [('shell',j,8,0) for j in range(3)]:
        lost = groups[key][0]
        assert not intact(p for g in groups.values() for p in g if p is not lost)
    for key in ['fall','feed','race',('melt',2),('pier',4),('pane',0,1,3),('abutment',4)]:
        assert not intact(p for k,g in groups.items() if key!=k for p in g)
    labels = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for tag,x,v,y in [('court',4,-8,.4),('deck',0,-70,9.4),
                      (('terrace',1,1),10,-30,3.4),(('rise',2,-1,5),-4,-54.2,7.6)]:
        keep = np.array([b.parameters.get('glass')!=tag for b in blocks])
        assert list(blocked(tri[keep[labels]],[(x,z+v,y)])),tag


def test_porphyra_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.porphyra import faults, intact, route
    from core.architecture.meteora import west
    from core.architecture.stone_routes import blocked
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,porphyra=True)))
    doc = c.compose()
    assert sum('purple' in p.parameters for p in doc.placements)>10000
    assert intact(doc.placements)
    z = west(c)
    blocks = [b for b in compile_document(doc).scene.blocks if b.mesh.bounds[0,2]<z]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(tri,z))
    assert not errors,errors[:3]
    for x,v,y in list(route())[::60]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+1,z+v])
        assert list(blocked(np.concatenate([tri,obstruction.triangles]),[(x,z+v,y)]))
    from core.architecture.porphyra import signature
    groups = {}
    for p in doc.placements:
        key = signature(p)
        if key is not None:
            groups.setdefault(key,[]).append(p)
    keys = [k for k in groups if isinstance(k,str) and k.startswith(('purple.','sinai.'))]
    assert len(keys)==134
    for key in keys + [('cap',i) for i in range(5)] + [('tower',1,9,3)]:
        lost = groups[key][0]
        assert not intact(p for g in groups.values() for p in g if p is not lost)
    for key in ['jet','feed',('leg',4),('vat',2,-1,3,4),('dip',0,1,3),('tray',1,2,7)]:
        assert not intact(p for k,g in groups.items() if key!=k for p in g)
    labels = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for tag,x,v,y in [('court',0,-34,9.4),('quay',5,-108,.4),(('mole',1),17,-126,.4),
                      (('landing',1),5,-70,6.4),(('rise',5),0,-6.2,1.6),(('step',2,5),5,-100.2,2.2)]:
        keep = np.array([b.parameters.get('purple')!=tag for b in blocks])
        assert list(blocked(tri[keep[labels]],[(x,z+v,y)])),tag


def test_loutra_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.loutra import faults, intact, route
    from core.architecture.meteora import west
    from core.architecture.stone_routes import blocked
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,loutra=True)))
    doc = c.compose()
    assert sum('thermal' in p.parameters for p in doc.placements)>10000
    assert intact(doc.placements)
    z = west(c)
    blocks = [b for b in compile_document(doc).scene.blocks if b.mesh.bounds[0,2]<z]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(tri,z))
    assert not errors,errors[:3]
    for x,v,y in list(route())[::60]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+1,z+v])
        assert list(blocked(np.concatenate([tri,obstruction.triangles]),[(x,z+v,y)]))
    from core.architecture.loutra import signature
    groups = {}
    for p in doc.placements:
        key = signature(p)
        if key is not None:
            groups.setdefault(key,[]).append(p)
    keys = [k for k in groups if isinstance(k,str) and k.startswith('loutra.')]
    assert len(keys)==63
    for key in keys + [('conch',s,k,7) for s in (-1,1) for k in range(12)] + [
            ('shell',k,9) for k in range(15)] + [('pila',2,3,5,k) for k in range(6)]:
        lost = groups[key][0]
        assert not intact(p for g in groups.values() for p in g if p is not lost)
    for key in ['water','channel',('leg',4),('pool',1,2,3),('fan','+1-1')]:
        assert not intact(p for k,g in groups.items() if key!=k for p in g)
    labels = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for j in range(3):
        d,h = 20+26*j,3.4+3*j
        for tag,x,v,y in [(('table',j,1,1),1,-d-1,h),(('step',j,5),0,-d+13.8,h-1.8)]:
            keep = np.array([b.parameters.get('thermal')!=tag for b in blocks])
            assert list(blocked(tri[keep[labels]],[(x,z+v,y)])),tag


def test_pyrsos_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.pyrsos import faults, intact, route
    from core.architecture.meteora import west
    from core.architecture.stone_routes import blocked
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,pyrsos=True)))
    doc = c.compose()
    assert sum('torch' in p.parameters for p in doc.placements)>10000
    assert intact(doc.placements)
    z = west(c)
    blocks = [b for b in compile_document(doc).scene.blocks if b.mesh.bounds[0,2]<z]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(tri,z))
    assert not errors,errors[:3]
    lo,hi = tri.min(1),tri.max(1)
    def nearby(x,v):
        return (lo[:,0]<=x+.01)&(hi[:,0]>=x-.01)&(lo[:,2]<=z+v+.01)&(hi[:,2]>=z+v-.01)
    for x,v,y in list(route())[::60]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+1,z+v])
        assert list(blocked(np.concatenate([tri[nearby(x,v)],obstruction.triangles]),[(x,z+v,y)]))
    from core.architecture.pyrsos import signature
    groups = {}
    for p in doc.placements:
        key = signature(p)
        if key is not None:
            groups.setdefault(key,[]).append(p)
    keys = [k for k in groups if isinstance(k,str) and k.startswith('pyrsos.')]
    assert len(keys)==112
    critical = [groups[k][0] for k in keys]
    critical.extend(groups[k][0] for k in groups if k not in keys)
    assert intact(critical)
    for key in keys + [('ramp',i) for i in range(259)] + [('cap',k,11) for k in range(14)]:
        lost = groups[key][0]
        assert not intact(p for p in critical if p is not lost)
    for key in ['flow',('bond',1),('leg',0,4),('tank',1,2),('fan','+1-1')]:
        assert not intact(p for k,g in groups.items() if key!=k for p in g)
    labels = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for i in range(0,256,16):
        x,v,y = list(route())[86+3*i+1]
        keep = np.array([b.parameters.get('torch')!=('ramp',i) for b in blocks])
        assert list(blocked(tri[nearby(x,v)&keep[labels]],[(x,z+v,y)]))


def test_metaxa_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.metaxa import DATUM, faults, intact, route
    from core.architecture.meteora import west
    from core.architecture.stone_routes import blocked
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,metaxa=True)))
    doc = c.compose()
    assert sum('silk' in p.parameters for p in doc.placements)>10000
    assert intact(doc.placements)
    z = west(c)
    blocks = [b for b in compile_document(doc).scene.blocks if b.mesh.bounds[0,2]<z]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(tri,z))
    assert not errors,errors[:3]
    lo,hi = tri.min(1),tri.max(1)
    def nearby(x,v):
        return (lo[:,0]<=x+.01)&(hi[:,0]>=x-.01)&(lo[:,2]<=z+v+.01)&(hi[:,2]>=z+v-.01)
    for x,v,y in list(route())[::10]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+DATUM+1,z+v])
        assert list(blocked(np.concatenate([tri[nearby(x,v)],obstruction.triangles]),[(x,z+v,y+DATUM)]))
    from core.architecture.metaxa import signature
    groups = {}
    for p in doc.placements:
        key = signature(p)
        if key is not None:
            groups.setdefault(key,[]).append(p)
    keys = [k for k in groups if isinstance(k,str) and k.startswith('metaxa.')]
    assert len(keys)==73
    critical = [g[0] for g in groups.values()]
    assert intact(critical)
    cuts = keys + [('axle',i) for i in range(5)]
    cuts += [(('rim',0,i,s),0) for i in range(24) for s in (-1,1)]
    cuts += [(('skein',i),0) for i in range(6)]
    for j in range(3):
        cuts += [('shell',j,k,9) for k in range(15)]
        for s in (-1,1):
            cuts += [(('warp',j,s,t,0),0) for t in (-2,2)]
            for tag in [('dye',j,s),('fan',j,f'{s:+d}+1')]:
                assert not intact(p for k,g in groups.items() if k!=tag for p in g)
    for key in cuts:
        lost, = groups[key]
        assert not intact(p for p in critical if p is not lost)
    labels = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for j in range(3):
        for i in range(10):
            v,y = -52.2-12*j-.4*i,.2-2*j-.2*i
            keep = np.array([b.parameters.get('silk')!=('step',j,i) for b in blocks])
            assert list(blocked(tri[nearby(0,v)&keep[labels]],[(0,z+v,y+DATUM)]))


def test_pege_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.pege import DATUM, faults, intact, route
    from core.architecture.meteora import west
    from core.architecture.stone_routes import blocked
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,pege=True)))
    doc = c.compose()
    assert sum('springwork' in p.parameters for p in doc.placements)>10000
    assert intact(doc.placements)
    z = west(c)-2
    blocks = [b for b in compile_document(doc).scene.blocks if b.mesh.bounds[0,2]<z]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(tri,z))
    assert not errors,errors[:3]
    lo,hi = tri.min(1),tri.max(1)
    def nearby(x,v):
        return (lo[:,0]<=x+.01)&(hi[:,0]>=x-.01)&(lo[:,2]<=z+v+.01)&(hi[:,2]>=z+v-.01)
    for x,v,y in list(route())[::10]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+DATUM+1,z+v])
        assert list(blocked(np.concatenate([tri[nearby(x,v)],obstruction.triangles]),[(x,z+v,y+DATUM)]))
    from core.architecture.pege import signature
    groups = {}
    for p in doc.placements:
        key = signature(p)
        if key is not None:
            groups.setdefault(key,[]).append(p)
    keys = [k for k in groups if isinstance(k,str) and k.startswith('pege.')]
    assert len(keys)==36
    critical = [g[0] for g in groups.values()]
    assert intact(critical)
    cuts = keys[:]
    for j in range(3):
        cuts += [('skin',j,k,(k*7)%64) for k in range(20)]
        for s in (-1,1):
            cuts += [('pipe',j,s,k) for k in range(2)]
            cuts += [('boiler',j,s,k,9) for k in range(5)]
        for v in range(4,12):
            for k in range(5):
                assert not intact(p for p in critical if signature(p)!=('pila',j,0,v,k))
    for key in cuts:
        lost, = groups[key]
        assert not intact(p for p in critical if p is not lost)
    labels = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for j in range(3):
        for i in range(10):
            v,y = -.2-12*j-.4*i,.2-2*j-.2*i
            keep = np.array([b.parameters.get('springwork')!=('step',j,i) for b in blocks])
            assert list(blocked(tri[nearby(0,v)&keep[labels]],[(0,z+v,y+DATUM)]))


def test_limen_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.limen import DATUM, faults, intact, route
    from core.architecture.meteora import west
    from core.architecture.stone_routes import blocked
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,limen=True)))
    doc = c.compose()
    assert sum('naval' in p.parameters for p in doc.placements)>10000
    assert intact(doc.placements)
    z = west(c)-2
    blocks = [b for b in compile_document(doc).scene.blocks if b.mesh.bounds[0,2]<z]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(tri,z))
    assert not errors,errors[:3]
    lo,hi = tri.min(1),tri.max(1)
    def nearby(x,v):
        return (lo[:,0]<=x+.01)&(hi[:,0]>=x-.01)&(lo[:,2]<=z+v+.01)&(hi[:,2]>=z+v-.01)
    for x,v,y in list(route())[::10]:
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+DATUM+1,z+v])
        assert list(blocked(np.concatenate([tri[nearby(x,v)],obstruction.triangles]),[(x,z+v,y+DATUM)]))
    from core.architecture.limen import signature
    groups = {}
    for p in doc.placements:
        key = signature(p)
        if key is not None:
            groups.setdefault(key,[]).append(p)
    keys = [k for k in groups if isinstance(k,str) and k.startswith('limen.')]
    assert len(keys)==62
    critical = [g[0] for g in groups.values()]
    assert intact(critical)
    cuts = keys + [('belt',i) for i in range(64)]
    for i in range(64):
        cuts.extend([('sail',i,i%10),('cap',i,i%18)])
    for key in cuts:
        lost, = groups[key]
        assert not intact(p for p in critical if p is not lost)
    labels = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    for x,v,y in route():
        if x==-4.5 and v>-38 and round((-v-8)%10,2)>=6:
            j = int((-v-8)//10)
            key = ('step',j,round((-v-14.2-10*j)/.4))
        elif x>10 and y>.4:
            k = round((y-.6)/.2)
            i = round(np.arctan2(v+21,x-10)*60/np.pi-.5)
            key = ('tread',k//2,i,k%2)
        else:
            continue
        ids = np.flatnonzero(nearby(x,v))
        keep = [n for n in ids if blocks[labels[n]].parameters.get('naval')!=key]
        assert list(blocked(tri[keep],[(x,z+v,y+DATUM)])),key


def test_chrysion_damage():
    import numpy as np
    from trimesh.creation import box
    from core.architecture.compiler import compile_document
    from core.architecture.chrysion import DATUM, faults, intact, route
    from core.architecture.meteora import west
    from core.architecture.stone_routes import blocked
    c = Church(BuildRequest(product='byzantine-church',variant='five-dome',detail='concept',
                            width=26,height=35,depth=40,bays=16,
                            parameters=dict(triconch=True,chrysion=True)))
    doc = c.compose()
    assert sum('exchange' in p.parameters for p in doc.placements)>10000
    assert intact(doc.placements)
    z = west(c)-2
    blocks = [b for b in compile_document(doc).scene.blocks if b.mesh.bounds[0,2]<z]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(tri,z))
    assert not errors,errors[:3]
    from core.architecture.chrysion import steps, signature
    groups = {}
    for p in doc.placements:
        groups.setdefault(signature(p),[]).append(p)
    critical = [g[0] for g in groups.values()]
    assert intact(critical)
    cuts = [k for k in groups if isinstance(k,str) and k.startswith('chrysion.')]
    assert len(cuts)==42
    for i in range(72):
        cuts.extend([('belt',i),('sail',i,i%12),('gore',i,i%18)])
    for j in range(4):
        for n in range(3):
            for i in range(24):
                cuts.append(('vat',j,n,i,i%3))
    for key in cuts:
        lost, = groups[key]
        assert not intact(p for p in critical if p is not lost)
    labels = np.repeat(np.arange(len(blocks)),[len(b.mesh.faces) for b in blocks])
    lo,hi = tri.min(1),tri.max(1)
    for key,(x,v,y) in steps():
        ids = np.flatnonzero((lo[:,0]<=x+.01)&(hi[:,0]>=x-.01)&(lo[:,2]<=z+v+.01)&(hi[:,2]>=z+v-.01))
        keep = [n for n in ids if blocks[labels[n]].parameters.get('exchange')!=key]
        sample = [(x,z+v,y+DATUM)]
        assert list(blocked(tri[keep],sample)),key
        obstruction = box(extents=[.2,.3,.2]).apply_translation([x,y+DATUM+1,z+v])
        assert list(blocked(np.concatenate([tri[ids],obstruction.triangles]),sample))
