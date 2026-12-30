import numpy as np
from core.architecture.abbey import refectory, entrance, clear_aisle
from core.architecture.cathedral import ARCHITECT, BuildDocument, BuildRequest, Cathedral
from core.architecture.compiler import compile_document


def test_refectory():
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'refectory':True}))
    x,z = entrance(c)
    refectory(c,x,z)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = [b.mesh.bounds for b in blocks]
    assert clear_aisle(c,boxes)
    for v in (.3,8,15):
        p = np.array([x,c.b+1,z-v])
        assert not clear_aisle(c,[*boxes,[p-.1,p+.1]])
    for ring in range(32):
        stones = [b.mesh for b in blocks if b.parameters.get('ring')==ring
                  and b.parameters['component_role']=='cloister_rib']
        def keyed(chain):
            return all((np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2).min(1)<1e-5).sum()>=4
                       for a,b in zip(chain,chain[1:]))
        assert len(stones)==31 and all(m.is_volume for m in stones)
        assert keyed(stones) and not keyed(stones[:15]+stones[16:])


def test_dorter_night_stair():
    from core.architecture.abbey import dormitory, night_route
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'dormitory':True}))
    x,z = entrance(c)
    dormitory(c,x+9.6,z)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert night_route(c,boxes)
    for i in (0,12,23):
        p = np.array([x+11.8,c.b+.18*(i+1),z-3.75-.3*i])
        keep = abs(boxes[:,1,1]-p[1])>.00001
        tread = (boxes[:,0,2]<p[2]) & (boxes[:,1,2]>p[2]) & (boxes[:,0,0]>x+10.9)
        assert not night_route(c,boxes[keep | ~tread])
        assert not night_route(c,[*boxes,[p+[0,.8,0],p+[.1,1,.1]]])


def test_infirmary():
    from core.architecture.infirmary import ward, rounds, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'infirmary':True}))
    assert c.cloister
    ward(c)
    x,z = site(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    # Include the existing walk floor at the link's threshold.
    walk = [[x-1,0,z-7],[x+1,c.b,z-4]]
    assert rounds(c,[*boxes,walk])
    assert not rounds(c,[walk]+[box for box,b in zip(boxes,blocks) if b.parameters.get('register')!='link'])
    for u,v in [(0,-2),(0,0),(0,13),(-2,2),(2,22)]:
        p = np.array([x+u,c.b+1,z+v])
        assert not rounds(c,[*boxes,walk,[p-.1,p+.1]])
    cells = {}
    for b in blocks:
        if b.parameters.get('register')=='ward_web':
            assert b.mesh.is_volume
            cells.setdefault(tuple(b.parameters['cell']),[]).append(b.mesh.volume)
    assert len(cells)==18
    volumes = [sum(parts) for parts in cells.values()]
    assert np.allclose(volumes,volumes[0])
    assert not np.isclose(sum(cells[(0,3)][1:]),volumes[0])


def test_matins_passage():
    from core.architecture.abbey import dormitory
    from core.architecture.matins import plan, faults
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'matins':True,'dormitory':True}))
    x,z,e,n,start = plan(c)
    dormitory(c,x,z+14.1)
    c.foundation()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert not list(faults(c,boxes))
    for part in ('vesper_step','bridge','landing'):
        assert list(faults(c,boxes[[b.parameters.get('register')!=part for b in blocks]]))
    for u,v,y in [(x+4,z,5),(e,z,5),(e,0,5),(e,n,5),(start+4,n,3),(start-1,n,1)]:
        p = np.array([u,c.b+y,v])
        assert list(faults(c,[*boxes,[p-.1,p+.1]]))
    ring = [b.mesh for b in blocks if b.parameters.get('register')=='matins' and
            b.parameters['component_role']=='cloister_rib' and tuple(b.parameters['bay'])==(3,12)]
    def joined(chain):
        return all((np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2).min(1)<1e-5).sum()>=4
                   for a,b in zip(chain,chain[1:]))
    assert len(ring)==13 and joined(ring) and not joined(ring[:6]+ring[7:])


def test_great_chapter():
    from core.architecture.cloister import chapter_house
    from core.architecture.great_chapter import faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'great_chapter':True}))
    x,z = site(c)
    chapter_house(c,x-16,z)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert not list(faults(c,boxes))
    assert list(faults(c,boxes[[b.parameters.get('register')!='council' for b in blocks]]))
    for u,v in [(-15,0),(-7,0),(-5,0),(-2,0),(2,0),(0,2),(0,-2)]:
        p = np.array([x+u,c.b+1,z+v])
        assert list(faults(c,[*boxes,[p-.1,p+.1]]))
    palm = sorted([b.mesh.bounds[:,1] for b in blocks if b.parameters.get('register')=='palm'],key=min)
    def carries(rows):
        return np.allclose([c.b]+[b for a,b in rows],[a for a,b in rows]+[c.b+6.6])
    assert carries(palm) and not carries(palm[:2]+palm[3:])
    cells = {}
    for b in blocks:
        p = b.parameters
        if p.get('register')=='palm_vault' and p['unit']=='fan':
            assert b.mesh.is_volume
            cells.setdefault(tuple(p['cell']),[]).append(b.mesh.volume)
    assert len(cells)==4
    for stones in cells.values():
        assert np.isclose(sum(stones),sum(cells[(-1,0)]))
        assert not np.isclose(sum(stones[1:]),sum(stones))


def test_pilgrims_hospital():
    from core.architecture.hospice import guest_gate, faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'hospice':True}))
    guest_gate(c)
    from core.architecture.masonry import placement_is_masonry_cube, placement_is_oversized
    assert not any(placement_is_oversized(p) for p in c.placements if placement_is_masonry_cube(p))
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert not list(faults(c,boxes))
    for part in ('causeway','chapel_flags','terrace','mercy_step'):
        assert list(faults(c,boxes[[b.parameters.get('register')!=part for b in blocks]]))
    x,z = site(c)
    for u,v,y in [(0,-2,1),(0,18,1),(-3,7.5,1),(3,1.5,1),(4.8,8,4),(3,13.5,6),(0,5,6)]:
        p = np.array([x+u,c.b+y,z+v])
        assert list(faults(c,[*boxes,[p-.1,p+.1]]))
    for j in range(30):
        chain = [b.mesh for b in blocks if b.parameters.get('register')=='gate_vault'
                 and b.parameters['ring']==j]
        def joined(row):
            return all((np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2).min(1)<1e-5).sum()>=4
                       for a,b in zip(row,row[1:]))
        assert len(chain)==23 and all(m.is_volume for m in chain)
        assert joined(chain) and not joined(chain[:11]+chain[12:])


def test_four_fires():
    from core.architecture.kitchen import faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant',
                               parameters={'kitchen':True}))
    refectory(c,*entrance(c))
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert not list(faults(c,boxes))
    for part in ('service','court','invert','cover','pavement'):
        assert list(faults(c,boxes[[b.parameters.get('register')!=part for b in blocks]]))
    x,z = site(c)
    for u,v,y in [(0,16,1),(0,10,1),(0,6,1),(2,1,-.2),(-2,1,-.2),(0,0,14),(2,2,1),(-2,-2,1)]:
        p = np.array([x+u,c.b+y,z+v])
        assert list(faults(c,[*boxes,[p-.06,p+.06]]))
    def joined(row):
        return all((np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2).min(1)<1e-5).sum()>=4
                   for a,b in zip(row,row[1:]))
    for part,count,key in [('service_vault',12,'ring'),('smoke',16,'course')]:
        for j in range(count):
            row = [b.mesh for b in blocks if b.parameters.get('register')==part and b.parameters[key]==j]
            assert all(m.is_volume for m in row)
            if part=='smoke':
                row.append(row[0])
            mid = len(row)//2
            assert joined(row) and not joined(row[:mid]+row[mid+1:])


def test_physic_garden():
    from core.architecture.infirmary import ward, site
    from core.architecture.physic import faults
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant',
                               parameters={'physic':True}))
    ward(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    bases = [b for b in blocks if b.parameters.get('register')=='garden_pier'
             and abs(b.mesh.bounds[0,1]-c.b)<1e-5]
    assert len(bases)==24
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert not list(faults(c,boxes))
    for part in ('walk','ward','choir','gradus','sanctuary'):
        assert list(faults(c,boxes[[b.parameters.get('register')!=part for b in blocks]]))
    x,z = site(c)
    for u,v in [(6.3,6),(6.3,18),(8.6,12),(20.6,12),(16,6),(12,18),(0,24.3),(0,33.2),(0,34.5)]:
        p = np.array([x+u,c.b+1,z+v])
        assert list(faults(c,[*boxes,[p-.08,p+.08]]))
    for part,count in [('garden_web',12),('chapel_web',3)]:
        cells = {}
        for b in blocks:
            if b.parameters.get('register')==part:
                assert b.mesh.is_volume
                cells.setdefault(tuple(b.parameters['cell']),[]).append(b.mesh.volume)
        assert len(cells)==count
        volume = sum(next(iter(cells.values())))
        for stones in cells.values():
            assert np.isclose(sum(stones),volume)
            assert not np.isclose(sum(stones[:-1]),volume)


def test_great_drain():
    from core.architecture.abbey import dormitory, night_route
    from core.architecture.waterworks import faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant',
                               parameters={'waterworks':True}))
    x,z = entrance(c)
    dormitory(c,x+9.6,z)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert night_route(c,boxes)
    assert not list(faults(c,boxes))
    for part in ('invert','bridge','aisle','garth'):
        assert list(faults(c,boxes[[b.parameters.get('register')!=part for b in blocks]]))
    x,z = site(c)
    for u,v,y in [(-12,-1,1.5),(12,-1,.6),(0,4,5),(0,2.1,5),(-9.6,35.5,1)]+[
            (-5.775+i*1.65,-1,4.4) for i in range(8)]:
        p = np.array([x+u,c.b+y,z+v])
        assert list(faults(c,[*boxes,[p-.08,p+.08]]))
    rings = {}
    for b in blocks:
        part = b.parameters.get('register')
        if part in ('necessary','race'):
            assert b.mesh.is_volume
            rings.setdefault((part,round(b.mesh.centroid[0],4)),[]).append(b.mesh)
    assert len(rings)==48
    def joined(row):
        return all((np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2).min(1)<1e-5).sum()>=4
                   for a,b in zip(row,row[1:]))
    for row in rings.values():
        assert len(row)==19 and joined(row) and not joined(row[:9]+row[10:])


def test_great_peter():
    from core.architecture.abbey_tower import accessible, belfry, site
    from core.architecture.foundry import faults, mould_house
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant',
                               parameters={'foundry':True}))
    belfry(c)
    mould_house(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert accessible(c,boxes)
    assert not list(faults(c,boxes))
    for part in ('apron','pit_step','pit','walk','lift_step','landing','bridge'):
        assert list(faults(c,boxes[[b.parameters.get('register')!=part for b in blocks]]))
    x,z = site(c)
    for u,v,y in [(0,-38.5,1),(-1.75,-27,-.4),(0,-24.15,-1),(3.2,-28,1),
                  (3.2,-21,3),(2,-17,5),(0,-13.9,5),(0,-8,5),(0,-3.6,5)]:
        p = np.array([x+u,c.b+y,z+v])
        assert list(faults(c,[*boxes,[p-.08,p+.08]]))
    cells = [[] for _ in range(3)]
    for b in blocks:
        if b.parameters.get('register') in ('mould_web','peter'):
            assert b.mesh.is_volume
            if 'cell' in b.parameters:
                cells[b.parameters['cell']].append(b.mesh.volume)
    for cell in cells:
        assert np.isclose(sum(cell),sum(cells[0])) and not np.isclose(sum(cell[:-1]),sum(cells[0]))


def test_golden_fleece():
    from core.architecture.wool_exchange import exchange, faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept',variant='rayonnant',
                               parameters={'wool_exchange':True}))
    exchange(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert not list(faults(c,boxes))
    for part in ('market','forecourt','merchant','landing','guild_flags','approach'):
        assert next(faults(c,boxes[[b.parameters.get('register')!=part for b in blocks]]),None)
    x,z = site(c)
    for u,v,y in [(0,18,1),(3,-14.4,1),(4,5,1),(-4,0,1),(2,-10,1),(3,-21,5),(-3,-17,8),
                  (3,-13,8),(-3,-12,9),(0,9,8),(3,6,9)]:
        p = np.array([x+u,c.b+y,z+v])
        assert next(faults(c,[*boxes,[p-.08,p+.08]]),None)
    rings = [[] for _ in range(90)]
    cells = [[] for _ in range(8)]
    for b in blocks:
        part = b.parameters.get('register')
        if part in ('fleece','guild'):
            assert b.mesh.is_volume
            if part=='fleece':
                rings[b.parameters['ring']].append(b.mesh)
            else:
                cells[b.parameters['cell']].append(b.mesh.volume)
    for cell in cells:
        assert np.isclose(sum(cell),sum(cells[0])) and not np.isclose(sum(cell[:-1]),sum(cells[0]))
    def continuous(row):
        return all((np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2).min(1)<1e-5).sum()>=4
                   for a,b in zip(row,row[1:]))
    for row in rings:
        assert len(row)==19 and continuous(row) and not continuous(row[:9]+row[10:])


def test_saint_james():
    from core.architecture.hospice import guest_gate, site
    from core.architecture.pilgrim import longhouse, faults
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'pilgrim':True}))
    guest_gate(c)
    longhouse(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert not list(faults(c,boxes))
    for part in ('link','pilgrim_flags','hearth','hospital','mercy_step','chapel_flags'):
        assert next(faults(c,boxes[[b.parameters.get('register')!=part for b in blocks]]),None)
    x,z = site(c)
    for u,v,y in [(0,20,1),(0,70,1),(1.6,27,1),(-1.6,49,1),(4.8,6,3),(0,8,6)]+[
            (s*u,v,y) for s in (-1,1) for v in (34,58) for u,y in [(4,1),(5.44,5),(5.44,12)]]:
        p = np.array([x+u,c.b+y,z+v])
        assert next(faults(c,[*boxes,[p-.08,p+.08]]),None)
    cells = [[] for _ in range(6)]
    for b in blocks:
        if b.parameters.get('register')=='pilgrim_web':
            assert b.mesh.is_volume
            cells[b.parameters['cell']].append(b.mesh.volume)
    for cell in cells:
        assert np.isclose(sum(cell),sum(cells[0])) and not np.isclose(sum(cell[:-1]),sum(cells[0]))


def test_lazarus():
    from core.architecture.infirmary import ward
    from core.architecture.lazarus import faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'lazarus':True}))
    ward(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert not list(faults(c,boxes)), list(faults(c,boxes))[:3]
    for part in ('ward','hospital_flags','dispensary_step','dispensary'):
        assert next(faults(c,boxes[[b.parameters.get('register')!=part for b in blocks]]),None)
    x,z = site(c)
    for u,v,y in [(0,0,1),(0,13,1)]+[(s*u,v,y) for s in (-1,1) for u,v,y in
            [(5.5,29,1),(4.7,15,1),(1.45,23,1),(1.45,29,5),(6,33,5)]]:
        p = np.array([x+u,c.b+y,z+v])
        assert next(faults(c,[*boxes,[p-.08,p+.08]]),None)
    cells = {(u,j):[] for u in (-6,0,6) for j in range(6)}
    for b in blocks:
        if b.parameters.get('register')=='lazarus_web':
            assert b.mesh.is_volume
            cells[tuple(b.parameters['cell'])].append(b.mesh.volume)
    for cell in cells.values():
        assert np.isclose(sum(cell),sum(cells[0,0])) and not np.isclose(sum(cell[:-1]),sum(cells[0,0]))


def test_watermill():
    from core.architecture.infirmary import ward
    from core.architecture.watermill import faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'watermill':True}))
    ward(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    x,z = site(c)
    assert not list(faults(c,boxes)), list(faults(c,boxes))[:3]
    for part in ('race_bed','flags','loft','mill_step','bridge'):
        assert next(faults(c,np.delete(boxes,[i for i,b in enumerate(blocks)
                    if b.parameters.get('register')==part],axis=0)),None), part
    for s in (-1,1):
        for v,y in [(3,-4),(13,-4.8),(25,-4),(19,1),(25,5),(28,5)]:
            p = np.array([x+s*5,c.b+y,z+v])
            assert next(faults(c,np.vstack((boxes,[[p-.06,p+.06]]))),None)
    for part,count in [('float',64),('rim',128),('spoke',32),('quern',144)]:
        meshes = [b.mesh for b in blocks if b.parameters.get('register')==part]
        assert len(meshes)==count and all(m.is_volume for m in meshes)


def test_columba():
    from core.architecture.infirmary import ward
    from core.architecture.columba import faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'dovecote':True}))
    ward(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    errors = list(faults(c,boxes))
    assert not errors, errors[:3]
    for part in ('hall_flags','court','loft','tithe_step'):
        assert next(faults(c,boxes[[b.parameters.get('register')!=part for b in blocks]]),None)
    x,z = site(c)
    for u,v,y in [(0,0,1),(0,24,1),(0,27,1),(0,33,1)]+[
            (5*s,v,y) for s in (-1,1) for v,y in [(4,1),(11,5),(14,5),(23,5)]]:
        p = np.array([x+u,c.b+y,z+v])
        assert next(faults(c,np.vstack((boxes,[[p-.06,p+.06]]))),None)
    for part in ('skin','lip','web','mantle'):
        stones = [b for b in blocks if b.parameters.get('register')==part]
        assert len(stones)==768 and all(b.mesh.is_volume for b in stones)
        for course in {b.parameters['course'] for b in stones}:
            row = sorted((b for b in stones if b.parameters['course']==course),key=lambda b:b.parameters['sector'])
            assert len(row)==48
            if part!='web':
                def closed(chain):
                    return all((np.linalg.norm(a.mesh.vertices[:,None]-b.mesh.vertices,axis=2).min(1)<1e-5).sum()>=4
                               for a,b in zip(chain,chain[1:]+chain[:1]))
                assert closed(row) and not closed(row[1:])


def test_blaise_fullery():
    from core.architecture.infirmary import ward
    from core.architecture.watermill import faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'fullery':True}))
    ward(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    errors = list(faults(c,boxes))
    assert not errors, errors[:4]
    for part in ('sole','terrace','threshold','mill_step','loft','race_bed'):
        assert next(faults(c,boxes[[b.parameters.get('register')!=part for b in blocks]]),None),part
    x,z = site(c)
    for s in (-1,1):
        for u,v,y in [(5,6,-4),(5,13,-4.8),(5,19,1),(5,25,5),(7.5,33,5),(16,33,1),(22,33,6)]:
            p = np.array([x+s*u,c.b+y,z+v])
            assert next(faults(c,np.vstack((boxes,[[p-.06,p+.06]]))),None)
        bank = [b for b in blocks if b.parameters.get('bank')==s]
        for j in range(32):
            row = [b.mesh for b in bank if b.parameters.get('register')=='tunnel' and b.parameters['ring']==j]
            def joined(chain):
                return all((np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2).min(1)<1e-5).sum()>=4
                           for a,b in zip(chain,chain[1:]))
            assert len(row)==21 and joined(row) and not joined(row[:10]+row[11:])
        for i in range(4):
            cam,arm,head = [b.mesh for b in bank if b.parameters.get('station')==i]
            assert all(m.is_volume for m in (cam,arm,head))
            raised = (i%2==0)==(s>0)
            assert (cam.bounds[1,1]>c.b+1.3)==raised
            assert (head.bounds[0,1]>c.b+.7)==raised
            assert np.isclose(arm.bounds[1,1],head.bounds[1,1]+.2)


def test_vesper():
    from core.architecture.foundry import mould_house
    from core.architecture.vesper import faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'foundry':True}))
    mould_house(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    errors = list(faults(c,boxes))
    assert not errors, errors[:5]
    for part in ('bed','bed_step','kiln_flags','haul','pattern_floor','pattern_step'):
        assert next(faults(c,boxes[[b.parameters.get('register')!=part for b in blocks]]),None),part
    x,z = site(c)
    for s in (-1,1):
        for u,v,y in [(5,-57.8,15),(5,-59.6,1),(7.2,-49,0),(7.2,-52,-1),
                      (10,-45,3),(10,-55,5),(6,-40,1),(1,-51,1)]:
            p = np.array([x+s*u,c.b+y,z+v])
            assert next(faults(c,np.vstack((boxes,[[p-.06,p+.06]]))),None),(u,v)
        for part,n in [('flue',24),('hood',4),('casting',7)]:
            rows = {}
            for b in blocks:
                if b.parameters.get('bank')==s and b.parameters.get('register')==part:
                    assert b.mesh.is_volume
                    rows.setdefault(b.parameters['level'],[]).append(b.mesh.vertices)
            assert len(rows)==n
            def closed(ring):
                return all((np.linalg.norm(a[:,None]-b,axis=2).min(1)<1e-5).sum()>=4
                           for a,b in zip(ring,ring[1:]+ring[:1]))
            for row in rows.values():
                assert len(row)==24 and closed(row) and not closed(row[1:])


def test_raphael():
    from core.architecture.raphael import hospital, faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'raphael':True}))
    assert c.infirmary and c.cloister
    hospital(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    parts = np.array([b.parameters.get('raphael') for b in blocks])
    assert not list(faults(c,boxes))
    assert len({b.parameters['host_id'] for b in blocks if b.parameters.get('raphael')=='quilt'})==24
    for part in ('link','court','wards','wing','stair','gallery'):
        assert next(faults(c,boxes[parts!=part]),None),part
    x,z = site(c)
    for s in (-1,1):
        for u,v,y in [(.5,-23,1),(5,-19,1),(6,-17.4,1),(6,-12.6,3.5),(6,-8.2,6),
                      (6,-7,5.6),(24,-5.6,6),(18,-4,1),(25,0,1)]:
            p = np.array([x+s*u,c.b+y,z+v])
            assert next(faults(c,np.vstack((boxes,[[p-.06,p+.06]]))),None),(s,u,v)
        for u in range(-24,25,8):
            rib = [b.mesh.vertices for b in blocks if b.parameters.get('side')==s
                   and b.parameters.get('cell')==u and b.parameters.get('raphael')=='diagonal']

            def intact(chain):
                # Bent courses share cap centres, not the rotated rim vertices.
                return all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(chain,chain[1:]))

            assert len(rib)>=24 and intact(rib)
            for i in range(1,len(rib)-1):
                assert not intact(rib[:i]+rib[i+1:])


def test_emmaus():
    from core.architecture.emmaus import guesthouse, faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'emmaus':True}))
    assert c.pilgrim and c.cloister
    guesthouse(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    parts = np.array([b.parameters.get('emmaus') for b in blocks])
    assert not list(faults(c,boxes))
    assert len({b.parameters['host_id'] for b in blocks if b.parameters.get('emmaus')=='cover'})==40
    for part in ('court','hall','stair','landing','walk','chapel'):
        assert next(faults(c,boxes[parts!=part]),None),part
    x,z = site(c)
    for s in (-1,1):
        for u,v,y in [(.5,-12,1),(5,-11.6,1),(5.5,-9.8,1),(5.5,-5,3.5),(5.5,-1,5),
                      (5.5,22,1),(8,38,5),(9,10,1),(2,34,5)]:
            p = np.array([x+s*u,c.b+y,z+v])
            assert next(faults(c,np.vstack((boxes,[[p-.06,p+.06]]))),None),(s,u,v)
        for u in range(0,40,8):
            rib = [b.mesh.vertices for b in blocks if b.parameters.get('side')==s
                   and b.parameters.get('cell')==u and b.parameters.get('emmaus')=='diagonal']

            def intact(chain):
                # Bent courses share cap centres, not the rotated rim vertices.
                return all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(chain,chain[1:]))

            assert len(rib)>=24 and intact(rib)
            for i in range(1,len(rib)-1):
                assert not intact(rib[:i]+rib[i+1:])


def test_horologium():
    from core.architecture.horologium import transept, faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'horologium':True}))
    assert c.emmaus and c.pilgrim and c.cloister
    transept(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    tags = [b.parameters.get('horologium') for b in blocks]
    assert not list(faults(c,boxes))
    for part in ('link','crossing','parvis','rise','abutment','bridge'):
        assert next(faults(c,boxes[[t!=part for t in tags]]),None),part
    x,z = site(c)
    for s in (-1,1):
        for u,v,y in [(6,-19,1),(8,-17.8,1),(8,-10,5),(8,-2.2,9),(8,-1,9),(4,0,9),(.4,0,1)]:
            p = np.array([x+s*u,c.b+y,z+v])
            assert next(faults(c,np.vstack((boxes,[[p-.06,p+.06]]))),None),(s,u,v)
    for tag,count in [('house',12),('division',60),('spoke',12),('cable',2)]:
        assert len({b.parameters['host_id'] for b,t in zip(blocks,tags) if t==tag})==count
    for r in (.62,3.75,5.18,5.58):
        ring = [b.mesh.vertices for b,t in zip(blocks,tags) if t==('limb',r)]

        def closed(chain):
            return all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(chain,chain[1:]+chain[:1]))

        assert len(ring)>=5 and closed(ring)
        for i in range(len(ring)):
            assert not closed(ring[:i]+ring[i+1:])


def test_codex():
    from core.architecture.codex import library, faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'codex':True}))
    assert c.horologium and c.emmaus
    library(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('codex') for b in blocks]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert not list(faults(c,tri))
    spans = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    for part,point in zip(('link','court','market','up','down','archive','terrace','riser','landing','drum'),
                          [(-18,0,0),(0,0,0),(0,8,0),(8.5,2,.6),(13.5,6,-1.4),(13.5,18,-5),
                           (0,9,8),(0,13.2,8.2),(8,21,9),(0,41,10)]):
        damaged = tri[np.array([t!=part for t in tags])[spans]]
        assert not list(faults(c,tri,[point])) and list(faults(c,damaged,[point])),part
    x,z = site(c)
    for s in (-1,1):
        for u,v,y in [(0,12,0),(8.5,1.2,.2),(8.5,18.8,9),(6,21,9),(13.5,8,-2.4),
                      (13.5,32,-5),(0,8,8),(0,40,10)]:
            obstacle = np.array([x+s*u,c.b+y+1,z+v])+np.array([[-.3,0,-.3],[.3,0,-.3],[0,0,.3]])
            assert list(faults(c,np.vstack((tri,[obstacle])),[(s*u,v,y)])),(u,v,y)
    for part,n in [('folio',72),('chain',72),('up',90),('down',50)]:
        assert len({b.parameters['host_id'] for b,t in zip(blocks,tags) if t==part})==n
    for j in range(9):
        rib = [b.mesh.vertices for b,t in zip(blocks,tags) if t==('fan',j)]
        def intact(chain):
            return all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(chain,chain[1:]))
        assert len(rib)>=12 and intact(rib)
        for k in range(1,len(rib)-1):
            assert not intact(rib[:k]+rib[k+1:])


def test_lavatorium():
    from core.architecture.lavatorium import site, faults
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'lavatorium':True}))
    assert c.refectory and c.cloister
    refectory(c,*entrance(c))
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('lavatorium') for b in blocks]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert not list(faults(c,tri))
    spans = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    x,z = site(c)
    for tag,point in [('deck',(0,15,0)),('walk',(4,0,0)),('wall',(0,9.5,0)),
                      ('step',(2.9,-11,-.6)),('bank',(-2.9,-42,-6))]:
        assert list(faults(c,tri[np.array([t!=tag for t in tags])[spans]],[point]))
    for s in (-1,1):
        for u,v,y in [(0,18,0),(8,0,0),(4,0,0),(2.9,-10.2,-.2),(2.9,-24.2,-3.2),(2.9,-43,-6)]:
            obstacle = np.array([x+s*u,c.b+y+1,z+v])+np.array([[-.3,0,-.3],[.3,0,-.3],[0,0,.3]])
            assert list(faults(c,np.vstack((tri,[obstacle])),[(s*u,v,y)]))
    for tag in [('hip',i) for i in range(8)]+[('cross',s,j) for s in (-1,1) for j in range(4)]:
        chain = [b.mesh.vertices for b,t in zip(blocks,tags) if t==tag]
        def intact(parts):
            return all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(parts,parts[1:]))
        assert len(chain)>=6 and intact(chain)
        for k in range(1,len(chain)-1):
            assert not intact(chain[:k]+chain[k+1:])


def test_charnel_procession_and_damage():
    from core.architecture.charnel import site, faults
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'charnel':True}))
    assert c.refectory and c.cloister
    refectory(c,*entrance(c))
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('charnel') for b in blocks]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert not list(faults(c,tri))
    spans = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    x,z = site(c)
    for tag,point in [('choir',(0,1,0)),('raft',(0,-1,-6)),('crossing',(5,-14,-6)),
                      ('tread',(10,11,-.6)),('landing',(-10,-11,-6))]:
        assert list(faults(c,tri[np.array([t!=tag for t in tags])[spans]],[point]))
    for s in (-1,1):
        for u,v,y in [(0,6,0),(0,-6,-6),(8,14,0),(10,11,-.6),(10,5,-2),(10,-11,-6),(8,-14,-6)]:
            obstacle = np.array([x+s*u,c.b+y+1,z+v])+np.array([[-.3,0,-.3],[.3,0,-.3],[0,0,.3]])
            assert list(faults(c,np.vstack((tri,[obstacle])),[(s*u,v,y)]))
    assert len({b.parameters['host_id'] for b,t in zip(blocks,tags) if t=='casket'})==384
    for ring in (*range(20),*range(28,48)):
        chain = [b.mesh.bounds for b,t in zip(blocks,tags) if t=='vault' and b.parameters['ring']==ring]
        def closed(parts):
            return all(a[1,0]>=b[0,0]-1e-5 for a,b in zip(parts,parts[1:]))
        assert len(chain)==31 and closed(chain) and not closed(chain[:15]+chain[16:])
    for s in (-1,1):
        for j in range(6):
            chain = [b.mesh.vertices for b,t in zip(blocks,tags) if t==('rib',s,j)]
            def intact(parts):
                return all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(parts,parts[1:]))
            assert len(chain)>=10 and intact(chain)
            for k in range(1,len(chain)-1):
                assert not intact(chain[:k]+chain[k+1:])


def test_bourdon_pits_and_channel_damage():
    from core.architecture.bourdon import casting_hall, faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'bourdon':True}))
    assert c.foundry and c.campanile
    casting_hall(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('bourdon') for b in blocks]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert not list(faults(c,tri))
    spans = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    for tag,point in [('rise',(0,18.85,.18)),('landing',(0,13,3.24)),('test',(0,-17,3.24)),
                      ('nave',(0,1,3.24)),('kiln',(5,3,3.24)),('rim',(5.65,4.5,3.24)),
                      ('step',(5.65,5.45,3.06)),('pit',(-8,-10.4,.36))]:
        assert list(faults(c,tri[np.array([t!=tag for t in tags])[spans]],[point])),tag
    x,z = site(c)
    for s in (-1,1):
        for a in (-1,1):
            for u,v,y in [(2,3,3.24),(5.65,4.5,3.24),(5.65,7.25,1.98),(8,10.4,.36)]:
                p = np.array([x+s*u,c.b-2.52+y+1,z+a*v])
                obstacle = p+np.array([[-.3,0,-.3],[.3,0,-.3],[0,0,.3]])
                assert list(faults(c,np.vstack((tri,[obstacle])),[(s*u,a*v,y)]))
            for side in (-1,0,1):
                chain = [b.mesh.bounds for b,t in zip(blocks,tags) if t==('launder',s,a,side)]
                def continuous(parts):
                    ends = np.array(parts)-[x,c.b-2.52,z]
                    run = np.sort(a*ends[:,:,2],axis=1)
                    return (np.isclose(run[0,0],1.1) and np.isclose(run[-1,1],8)
                            and np.allclose(run[:-1,1],run[1:,0])
                            and np.allclose(np.diff(ends[:,0,1]),-.05))
                assert len(chain)==10 and continuous(chain)
                for k in range(10):
                    assert not continuous(chain[:k]+chain[k+1:])
    for u in (-8,0,8):
        for v in (-8,0,8):
            for s in (-1,1):
                ribs = [b.mesh.vertices for b,t in zip(blocks,tags) if t==('rib',u,v,s)]
                def intact(parts):
                    return all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(parts,parts[1:]))
                assert len(ribs)>=24 and intact(ribs)
                for k in range(1,len(ribs)-1):
                    assert not intact(ribs[:k]+ribs[k+1:])


def test_peregrinus_procession_and_rib_damage():
    from core.architecture.peregrinus import hospice, faults, site, grade
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'peregrinus':True}))
    assert c.foundry and c.campanile
    hospice(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('peregrinus') for b in blocks]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert not list(faults(c,tri))
    assert tags.count('quilt')==30
    spans = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    for tag,point in [('court',(1,-2,0)),('way',(3,-30,0)),('flags',(3,-66,0)),
                      ('deck',(1,-57,7.2)),('chapel',(-9,-81,9))]:
        assert list(faults(c,tri[np.array([t!=tag for t in tags])[spans]],[point]))
    x,z = site(c)
    for t in range(3,108,6):
        point = (8,-t,grade(t))
        p = np.array([x+8,c.b-2.52+.9+grade(t)+1,z-t])
        obstacle = p+np.array([[-.3,0,-.3],[.3,0,-.3],[0,0,.3]])
        assert list(faults(c,np.vstack((tri,[obstacle])),[point]))
    near = (tri[:,:,0].min(1)<=x+9)&(tri[:,:,0].max(1)>=x+7)
    strip,owners = tri[near],spans[near]
    ribs = {}
    for index,(tag,b) in enumerate(zip(tags,blocks)):
        if tag=='ramp':
            t = z-b.mesh.bounds[1,2]+.5
            u = b.mesh.bounds[:,0].mean()-x
            assert list(faults(c,strip[owners!=index],[(u,-t,grade(t))]))
        if isinstance(tag,tuple):
            ribs.setdefault(tag,[]).append(b.mesh.vertices)
    assert len(ribs)==36
    for chain in ribs.values():
        def intact(parts):
            return all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(parts,parts[1:]))
        assert len(chain)>=20 and intact(chain)
        for k in range(1,len(chain)-1):
            assert not intact(chain[:k]+chain[k+1:])


def test_salvia_terraces_spring_descent_and_rib_damage():
    from core.architecture.salvia import gardens, faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'salvia':True}))
    assert c.foundry and c.campanile
    gardens(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('salvia') for b in blocks]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert not list(faults(c,tri))
    assert tags.count('herb')==336 and tags.count('jar')==40
    spans = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    for tag,point in [('walk',(10,-44,3)),('bridge',(5,-90,6)),('deck',(0,-110,6)),
                      ('chapel',(0,-110,0)),('entry',(0,-1.8,0))]:
        assert list(faults(c,tri[np.array([t!=tag for t in tags])[spans]],[point]))
    x,z = site(c)
    near = (tri[:,:,0].min(1)<=x+2)&(tri[:,:,0].max(1)>=x-2)
    strip,owners = tri[near],spans[near]
    ribs = {}
    count = 0
    for index,(tag,b) in enumerate(zip(tags,blocks)):
        if tag in ('rise','descent'):
            p = b.mesh.bounds.mean(0)
            y = b.mesh.bounds[1,1]-c.b+1.62
            point = (p[0]-x,p[2]-z,y)
            if not list(faults(c,strip,[point])):
                assert list(faults(c,strip[owners!=index],[point]))
                p[1] = b.mesh.bounds[1,1]+1
                obstacle = p+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
                assert list(faults(c,np.vstack((strip,[obstacle])),[point]))
                count += 1
        if isinstance(tag,tuple):
            ribs.setdefault(tag,[]).append(b.mesh.vertices)
    assert count>=60 and len(ribs)==48
    for chain in ribs.values():
        def intact(parts):
            return all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(parts,parts[1:]))
        assert len(chain)>=20 and intact(chain)
        for k in range(1,len(chain)-1):
            assert not intact(chain[:k]+chain[k+1:])
    print(count,'tread removals and obstructions')


def test_bindery_press_yards_descent_and_rib_damage():
    from core.architecture.bindery import bindery, faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'bindery':True}))
    assert c.foundry and c.campanile
    bindery(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('bindery') for b in blocks]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert not list(faults(c,tri))
    assert tags.count('skin')==48 and tags.count('folio')==48
    assert tags.count('leaf')==18
    spans = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    for tag,point in [('scriptorium',(0,-27,9)),('crossing',(0,-53,9)),('hall',(0,-84,9)),
                      ('yard',(6,-63,6)),('yard',(-6,-51,3)),('yard',(6,-39,0))]:
        assert list(faults(c,tri[np.array([t!=tag for t in tags])[spans]],[point]))
    x,z = site(c)
    # Bin by stair station once; keep all triangles crossing the ray plane.
    low,high = tri[:,:,2].min(1),tri[:,:,2].max(1)
    stations = {}
    ribs = {}
    count = 0
    for index,(tag,b) in enumerate(zip(tags,blocks)):
        if tag in ('rise','descent'):
            p = b.mesh.bounds.mean(0)
            y = b.mesh.bounds[1,1]-c.b+1.62
            point = (p[0]-x,p[2]-z,y)
            station = round(p[2],4)
            if station not in stations:
                near = (low<=station+.001)&(high>=station-.001)
                stations[station] = tri[near],spans[near]
            strip,owners = stations[station]
            if not list(faults(c,strip,[point])):
                assert list(faults(c,strip[owners!=index],[point]))
                p[1] = b.mesh.bounds[1,1]+1
                obstacle = p+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
                assert list(faults(c,np.vstack((strip,[obstacle])),[point]))
                count += 1
        if isinstance(tag,tuple):
            ribs.setdefault(tag,[]).append(b.mesh.vertices)
    assert count==475 and len(ribs)==42
    for chain in ribs.values():
        def intact(parts):
            return all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(parts,parts[1:]))
        assert len(chain)>=20 and intact(chain)
        for k in range(1,len(chain)-1):
            assert not intact(chain[:k]+chain[k+1:])
    print(count,'tread removals and obstructions')


def test_mensa_pulpit_cellars_and_rib_damage():
    from core.architecture.mensa import mensa, faults, site
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'mensa':True}))
    assert c.foundry and c.campanile
    mensa(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('mensa') for b in blocks]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert not list(faults(c,tri))
    assert len(tags)>10000 and tags.count('trencher')==96
    assert tags.count('salt')==64 and tags.count('page')==2
    spans = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    for tag,point in [('court',(0,-4,0)),('salt_way',(6,-12,0)),('salt_way',(-6,-12,0)),
                      ('cellar',(0,-42,0)),('hall',(0,-40,9)),('balcony',(6,-45,13))]:
        assert list(faults(c,tri[np.array([t!=tag for t in tags])[spans]],[point]))
    x,z = site(c)
    # Bin by stair station once; keep all triangles crossing the ray plane.
    low,high = tri[:,:,2].min(1),tri[:,:,2].max(1)
    stations = {}
    ribs = {}
    count = 0
    for index,(tag,b) in enumerate(zip(tags,blocks)):
        if tag in ('rise','lower','reader'):
            p = b.mesh.bounds.mean(0)
            y = b.mesh.bounds[1,1]-c.b+1.62
            point = (p[0]-x,p[2]-z,y)
            station = round(p[2],4)
            if station not in stations:
                near = (low<=station+.001)&(high>=station-.001)
                stations[station] = tri[near],spans[near]
            strip,owners = stations[station]
            if not list(faults(c,strip,[point])):
                assert list(faults(c,strip[owners!=index],[point]))
                p[1] = b.mesh.bounds[1,1]+1
                obstacle = p+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
                assert list(faults(c,np.vstack((strip,[obstacle])),[point]))
                count += 1
        if isinstance(tag,tuple) and tag[0]=="rib":
            ribs.setdefault(tag,[]).append(b.mesh.vertices)
    assert count==267 and len(ribs)==64
    for chain in ribs.values():
        def intact(parts):
            return all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(parts,parts[1:]))
        assert len(chain)>=2 and intact(chain)
        assert np.linalg.norm(chain[0][-2]-chain[-1][-1])>8
        for k in range(1,len(chain)-1):
            assert not intact(chain[:k]+chain[k+1:])
    print(count,'tread removals and obstructions')


def test_cantorbell_moulds_transporter_and_damage():
    from core.architecture.cantorbell import cantorbell, faults, site, routes
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'cantorbell':True}))
    assert c.foundry and c.campanile
    cantorbell(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('cantorbell') for b in blocks]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(c,tri))
    assert not errors, errors[:10]
    x,z = site(c)
    spans = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    for tag,point in [('landing',(7,-30,15.18)),('viaduct',(21.6,20,15.18)),
                      ('return',(8,65.4,15.18)),('pivot',(20,65.4,15.38)),
                      *(('aisle',(14,-41-12*k,12.18-3*k)) for k in range(3))]:
        assert list(faults(c,tri[np.array([t!=tag for t in tags])[spans]],[point]))
    low,high = tri[:,:,2].min(1),tri[:,:,2].max(1)
    steps = [p for p in routes() if p[1]<0 and (p[0]==0 and p[1]>-28 or
             p[0]==14 and p[1]<-32 and (-p[1]-32)%12<6)]
    assert len(steps)==114
    for u,v,y in steps:
        mask = (low<=z+v)&(high>=z+v)
        strip = tri[mask]
        owners = spans[mask]
        candidates = [i for i in np.unique(owners) if tags[i] in ('rise','lower')]
        assert candidates and list(faults(c,strip[~np.isin(owners,candidates)],[(u,v,y)]))
        obstacle = [x+u,c.b-1.52+y,z+v]+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
        assert list(faults(c,np.vstack((strip,[obstacle])),[(u,v,y)]))
    assert tags.count('wheel')==4
    ribs, rings = {}, {}
    for tag,b in zip(tags,blocks):
        if isinstance(tag,tuple):
            if tag[0]=='rib':
                ribs.setdefault(tag,[]).append(b.mesh.vertices)
            else:
                rings.setdefault(tag[:3],[]).append(b.mesh.vertices)
    assert len(ribs)==30 and len(rings)==42
    for chain in ribs.values():
        assert all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(chain,chain[1:]))
        assert np.linalg.norm(chain[0][-2]-chain[-1][-1])>11
    for ring in rings.values():
        def joined(a,b):
            return (np.linalg.norm(a[:,None]-b,axis=2)<1e-5).sum()>=4
        for i in range(1,len(ring)-1):
            assert joined(ring[i-1],ring[i]) and joined(ring[i],ring[i+1])
            assert not joined(ring[i-1],ring[i+1])


def test_vinea_tithe_descent_and_vintage_damage():
    from core.architecture.vinea import vinea, site, faults, routes
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'vinea':True}))
    assert c.refectory and c.cloister
    vinea(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('vinea') for b in blocks]
    assert len(tags)>10000 and tags.count('must')==tags.count('ram')==9
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(c,tri))
    assert not errors, errors[:6]
    x,z = site(c)
    owners = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    lo,hi = tri[:,:,2].min(1),tri[:,:,2].max(1)
    count = 0
    for u,v,y in routes():
        if u or v>-30 or (-v-30)%18>=6:
            continue
        mask = (lo<=z+v)&(hi>=z+v)
        strip = tri[mask]
        removed = [i for i in np.unique(owners[mask]) if tags[i]=='step']
        assert removed and list(faults(c,strip[~np.isin(owners[mask],removed)],[(u,v,y)]))
        obstacle = [x+u,c.b+y+1,z+v]+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
        assert list(faults(c,np.vstack((strip,[obstacle])),[(u,v,y)]))
        count += 1
    assert count==45
    for tag in ('tithe','landing','aisle'):
        damaged = tri[np.array([t!=tag for t in tags])[owners]]
        samples = [(0,-15,0)] if tag=='tithe' else [
            (a,-40.4-18*k,-3*k-3) for k in range(3) for a in ([0] if tag=='landing' else [-9,9])]
        assert len(list(faults(c,damaged,samples)))==len(samples)
    rings,ribs = {},{}
    for b,tag in zip(blocks,tags):
        if isinstance(tag,tuple):
            if tag[0]=='rib':
                ribs.setdefault(tag,[]).append(b.mesh.vertices)
            else:
                rings.setdefault(tag[:3],[]).append(b.mesh.vertices)
    assert len(ribs)==36 and len(rings)==54
    for chain in ribs.values():
        assert all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(chain,chain[1:]))
        assert np.linalg.norm(chain[0][-2]-chain[-1][-1])>8
    for ring in rings.values():
        assert len(ring)==24
        for i,b in enumerate(ring):
            a,d = ring[i-1],ring[(i+1)%24]
            assert (np.linalg.norm(a[:,None]-b,axis=2)<1e-5).sum()==4
            assert np.linalg.norm(a[:,None]-d,axis=2).min()>.1


def test_hortus_dispensary_garth_and_lantern_damage():
    from core.architecture.hortus import hortus, site, routes, faults
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'hortus':True}))
    assert c.refectory and c.cloister
    hortus(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('hortus') for b in blocks]
    assert len(tags)>10000 and tags.count('jar')==256 and tags.count('linen')==24
    assert tags.count('bloom')==640
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(c,tri))
    assert not errors, errors[:5]
    x,z = site(c)
    owners = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    lo,hi = tri[:,:,2].min(1),tri[:,:,2].max(1)
    stairs = [p for p in routes() if 24<-p[1]<30 or 54<-p[1]<60]
    assert len(stairs)==30
    for u,v,y in stairs:
        mask = (lo<=z+v)&(hi>=z+v)
        strip = tri[mask]
        removed = [i for i in np.unique(owners[mask]) if tags[i]=='step']
        assert removed and list(faults(c,strip[~np.isin(owners[mask],removed)],[(u,v,y)]))
        obstacle = [x+u,c.b+y+1,z+v]+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
        assert list(faults(c,np.vstack((strip,[obstacle])),[(u,v,y)]))
    for tag,samples in [('bridge',[(0,-12,0)]),('theatre',[(0,-92,-6)]),
                        ('garden',[(u,v,y) for u in (-12,12) for v,y in [(-42,-3),(-72,-6)]])]:
        damaged = tri[np.array([t!=tag for t in tags])[owners]]
        assert len(list(faults(c,damaged,samples)))==len(samples)
    rings,ribs = {},{}
    for b,tag in zip(blocks,tags):
        if isinstance(tag,tuple):
            if tag[0]=='rib':
                ribs.setdefault(tag,[]).append(b.mesh.vertices)
            elif tag[0]!='bench':
                assert b.mesh.is_volume
                rings.setdefault(tag,[]).append(b.mesh.vertices)
    assert len(ribs)==88 and len(rings)==24
    for chain in ribs.values():
        assert all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(chain,chain[1:]))
        assert np.linalg.norm(chain[0][-2]-chain[-1][-1])>8
    for ring in rings.values():
        assert len(ring)==128
        for i,b in enumerate(ring):
            a,d = ring[i-1],ring[(i+1)%128]
            assert (np.linalg.norm(a[:,None]-b,axis=2)<1e-5).sum()==4
            assert np.linalg.norm(a[:,None]-d,axis=2).min()>1e-3


def test_granarium_bins_hoist_balance_and_damage():
    from core.architecture.granarium import granarium, site, faults, routes
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'granarium':True}))
    assert c.refectory and c.cloister
    granarium(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('granarium') for b in blocks]
    assert len(tags)>10000 and tags.count('wheat')==24*120 and tags.count('line')==12
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(c,tri))
    assert not errors, errors[:6]
    x,z = site(c)
    owners = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    lo,hi = tri[:,:,2].min(1),tri[:,:,2].max(1)
    stairs = [p for p in routes() if -p[1]>24 and (-p[1]-24)%16<6]
    assert len(stairs)==45
    for u,v,y in stairs:
        mask = (lo<=z+v)&(hi>=z+v)
        strip = tri[mask]
        removed = [i for i in np.unique(owners[mask]) if tags[i]=='step']
        assert removed and list(faults(c,strip[~np.isin(owners[mask],removed)],[(u,v,y)]))
        obstacle = [x+u,c.b+y+1,z+v]+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
        assert list(faults(c,np.vstack((strip,[obstacle])),[(u,v,y)]))
    for tag,samples in [('bridge',[(0,-12,0)]),('walk',[(a,-32-16*k,-3*k-3)
                                                for k in range(3) for a in (-21,0,21)])]:
        damaged = tri[np.array([t!=tag for t in tags])[owners]]
        assert len(list(faults(c,damaged,samples)))==len(samples)
    rings,ribs,lines = {},{},[]
    for b,tag in zip(blocks,tags):
        if tag=='line':
            lines.append(b.mesh.extents[1])
        if isinstance(tag,tuple):
            if tag[0]=='rib':
                ribs.setdefault(tag,[]).append(b.mesh.vertices)
            else:
                assert b.mesh.is_volume
                rings.setdefault(tag,[]).append(b.mesh.vertices)
    assert np.allclose(np.reshape(lines,(6,2)).sum(1),6.31)
    assert len(ribs)==8 and len(rings)==414
    for chain in ribs.values():
        assert all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(chain,chain[1:]))
        assert np.linalg.norm(chain[0][-2]-chain[-1][-1])>8
    for tag,ring in rings.items():
        assert len(ring)==(24 if tag[0]=='wheel' else 20)
        for i,b in enumerate(ring):
            a,d = ring[i-1],ring[(i+1)%len(ring)]
            assert (np.linalg.norm(a[:,None]-b,axis=2)<1e-5).sum()==4
            assert np.linalg.norm(a[:,None]-d,axis=2).min()>1e-3


def test_maree_damage():
    from core.architecture.maree import maree, site, faults, routes
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'maree':True}))
    assert c.refectory and c.cloister
    maree(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('maree') for b in blocks]
    assert len(tags)>10000 and tags.count('float')==64 and tags.count('spoke')==64
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(c,tri))
    assert not errors, errors[:6]
    x,z = site(c)
    owners = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    lo,hi = tri[:,:,2].min(1),tri[:,:,2].max(1)
    stairs = [p for p in routes() if p[0]==0 and 30<-p[1]<48]
    assert len(stairs)==45
    for u,v,y in stairs:
        mask = (lo<=z+v)&(hi>=z+v)
        strip = tri[mask]
        removed = [i for i in np.unique(owners[mask]) if tags[i]=='step']
        assert removed and list(faults(c,strip[~np.isin(owners[mask],removed)],[(u,v,y)]))
        obstacle = [x+u,c.b+y+1,z+v]+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
        assert list(faults(c,np.vstack((strip,[obstacle])),[(u,v,y)]))
    for tag,t,y,us in [('bridge',13,0,[0]),('crossing',27,0,[-12,12]),
                       ('deck',58,-9,[-12,12]),('quay',58,-9,[0])]:
        damaged = tri[np.array([v!=tag for v in tags])[owners]]
        assert len(list(faults(c,damaged,[(u,-t,y) for u in us])))==len(us)
    rings,ribs = {},{}
    for b,tag in zip(blocks,tags):
        if isinstance(tag,tuple):
            if tag[0].endswith('rib'):
                ribs.setdefault(tag,[]).append(b.mesh.vertices)
            else:
                assert b.mesh.is_volume
                rings.setdefault(tag,[]).append(b.mesh.vertices)
    assert len(rings)==56 and len(ribs)==58
    for chain in ribs.values():
        assert all(np.linalg.norm(a[-1]-b[-2])<1e-5 for a,b in zip(chain,chain[1:]))
    for tag,ring in rings.items():
        assert len(ring)==(16 if tag[0]=='mill' else 32)
        for i,b in enumerate(ring):
            a,d = ring[i-1],ring[(i+1)%len(ring)]
            assert (np.linalg.norm(a[:,None]-b,axis=2)<1e-5).sum()==4
            assert np.linalg.norm(a[:,None]-d,axis=2).min()>1e-3


def test_aumone_damage():
    from core.architecture.aumone import aumone, site, faults, routes
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'aumone':True}))
    assert c.refectory and c.cloister
    aumone(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('aumone') for b in blocks]
    assert len(tags)>10000 and tags.count('quilt')==40 and tags.count('loaf')==112
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(c,tri))
    assert not errors, errors[:6]
    x,z = site(c)
    owners = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    lo,hi = tri[:,:,2].min(1),tri[:,:,2].max(1)
    stairs = [p for p in routes() if p[0]==0 and any(t<-p[1]<t+6 for t in (30,48,66))]
    assert len(stairs)==45
    for u,v,y in stairs:
        mask = (lo<=z+v)&(hi>=z+v)
        strip = tri[mask]
        removed = [i for i in np.unique(owners[mask]) if tags[i]=='step']
        assert removed and list(faults(c,strip[~np.isin(owners[mask],removed)],[(u,v,y)]))
        obstacle = [x+u,c.b+y+1,z+v]+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
        assert list(faults(c,np.vstack((strip,[obstacle])),[(u,v,y)]))
    for tag,t,y,us in [('bridge',13,0,[0]),('ward',51,-3,[-12,12]),
                       ('apron',39,-3,[0]),('hall',87,-9,[0])]:
        damaged = tri[np.array([v!=tag for v in tags])[owners]]
        assert len(list(faults(c,damaged,[(u,-t,y) for u in us])))==len(us)
    chains = {}
    for b,tag in zip(blocks,tags):
        if isinstance(tag,tuple):
            chains.setdefault(tag,[]).append(b.mesh.vertices)
    assert len(chains)==90
    for tag,chain in chains.items():
        assert np.linalg.norm(chain[0][-2]-chain[-1][-1]) > (16 if tag[0]=='great_rib' else 8)
        for a,b in zip(chain,chain[1:]):
            assert np.linalg.norm(a[-1]-b[-2])<1e-5
        for a,b in zip(chain,chain[2:]):
            assert np.linalg.norm(a[-1]-b[-2])>1e-4


def test_librairie_damage():
    from core.architecture.librairie import librairie, site, faults, routes
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'librairie':True}))
    assert c.refectory and c.cloister
    librairie(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('librairie') for b in blocks]
    assert len(tags)>10000 and tags.count('folio')==40 and tags.count('chain')==360
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(c,tri))
    assert not errors, errors[:6]
    x,z = site(c)
    owners = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    lo,hi = tri[:,:,2].min(1),tri[:,:,2].max(1)
    stairs = [p for p in routes() if p[0]==0 and any(t<-p[1]<t+6 for t in (18,36,54))]
    assert len(stairs)==45
    for u,v,y in stairs:
        mask = (lo<=z+v)&(hi>=z+v)
        strip = tri[mask]
        removed = [i for i in np.unique(owners[mask]) if tags[i]=='step']
        assert removed and list(faults(c,strip[~np.isin(owners[mask],removed)],[(u,v,y)]))
        obstacle = [x+u,c.b+y+1,z+v]+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
        assert list(faults(c,np.vstack((strip,[obstacle])),[(u,v,y)]))
    for tag,t,y in [('bridge',13,0),('terrace',28,3),('terrace',46,6),('terrace',64,9),('podium',84,9)]:
        damaged = tri[np.array([v!=tag for v in tags])[owners]]
        assert list(faults(c,damaged,[(0,-t,y)]))
    cells = {tag:b.mesh.vertices for tag,b in zip(tags,blocks) if isinstance(tag,tuple) and tag[0]=='cell'}
    assert len(cells)==2048
    for (_,k,j,i),vertices in cells.items():
        for dk,dj,di in [(0,1,0),(int(i==7),0,1)]:
            if j+dj==32:
                continue
            other = cells['cell',(k+dk)%8,j+dj,(i+di)%8]
            assert (np.linalg.norm(vertices[:,None]-other,axis=2)<1e-5).sum()==4
    for k in range(8):
        chain = [b.mesh.vertices for b,tag in zip(blocks,tags) if tag==('radial',k)]
        assert len(chain)>=32
        for a,b in zip(chain,chain[1:]):
            assert np.linalg.norm(a[-1]-b[-2])<1e-5
        for a,b in zip(chain,chain[2:]):
            assert np.linalg.norm(a[-1]-b[-2])>1e-4


def test_paradis_damage():
    from core.architecture.paradis import paradis, site, faults, routes
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'paradis':True}))
    assert c.refectory and c.cloister
    paradis(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('paradis') for b in blocks]
    assert len(tags)>10000 and tags.count('cup')==60 and tags.count('boss')>=35
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(c,tri))
    assert not errors, errors[:6]
    x,z = site(c)
    owners = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    lo,hi = tri[:,:,2].min(1),tri[:,:,2].max(1)
    stairs = [p for p in routes() if p[0]==0 and any(t<-p[1]<t+6 for t in (30,54,78))]
    assert len(stairs)==45
    for u,v,y in stairs:
        mask = (lo<=z+v)&(hi>=z+v)
        strip = tri[mask]
        removed = [i for i in np.unique(owners[mask]) if tags[i]=='step']
        assert removed and list(faults(c,strip[~np.isin(owners[mask],removed)],[(u,v,y)]))
        obstacle = [x+u,c.b+y+1,z+v]+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
        assert list(faults(c,np.vstack((strip,[obstacle])),[(u,v,y)]))
    from core.architecture.paradis import dry_joints
    water = {tag:b.mesh.bounds for tag,b in zip(tags,blocks) if
             isinstance(tag,tuple) and tag[0] in ('spring','spill','reach','fall','tail')}
    assert len(water)==72 and not list(dry_joints(water))
    for tag in water:
        assert list(dry_joints({k:v for k,v in water.items() if k!=tag}))
        assert list(dry_joints({**water,tag:water[tag]+[0,.1,0]}))
    for tag,u,t,y in [('deck',0,13,0)]+[('crossing',s*4.6,t+a,y) for t,y in
            ((36,3),(60,6),(84,9)) for s in (-1,1) for a in (3,15)]:
        damaged = tri[np.array([v!=tag for v in tags])[owners]]
        assert list(faults(c,damaged,[(u,-t,y)]))


def test_vendange_damage():
    from core.architecture.vendange import vendange, site, faults, routes, leaks
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'vendange':True}))
    assert c.vinea and c.refectory
    vendange(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('vendange') for b in blocks]
    assert len(tags)>10000 and tags.count('bourdon')==9 and tags.count('wine')==20
    flow = {tag:b.mesh.bounds for tag,b in zip(tags,blocks) if isinstance(tag,tuple) and tag[0]=='juice'}
    assert len(flow)==30 and not list(leaks(flow))
    for tag in flow:
        assert list(leaks({k:v for k,v in flow.items() if k!=tag}))
        assert list(leaks({**flow,tag:flow[tag]+[0,.5,0]}))
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    samples = [p for p in routes() if p[1]<-84]
    errors = list(faults(c,tri,samples))
    assert not errors, errors[:6]
    x,z = site(c)
    owners = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    lo,hi = tri[:,:,2].min(1),tri[:,:,2].max(1)
    for u,v,y in samples:
        if u or (v<-90 and int(-v)%6):
            continue
        mask = (lo<=z+v)&(hi>=z+v)
        strip = tri[mask]
        removed = [i for i in np.unique(owners[mask]) if tags[i] in ('step','walk','cellar')]
        assert removed and list(faults(c,strip[~np.isin(owners[mask],removed)],[(u,v,y)]))
        obstacle = [x+u,c.b+y+1,z+v]+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
        assert list(faults(c,np.vstack((strip,[obstacle])),[(u,v,y)]))


def test_froment_damage():
    from core.architecture.froment import froment, site, routes, faults, breaks
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'froment':True}))
    assert c.granarium and c.refectory
    froment(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('froment') for b in blocks]
    assert len(tags)>10000 and tags.count('beam')==12 and tags.count('pan')==24
    x,z = site(c)
    parts = {tag[1:]:b.mesh.vertices-[x,c.b,z] for tag,b in zip(tags,blocks)
             if isinstance(tag,tuple) and tag[0]=='slide'}
    assert len(parts)==240 and not list(breaks(parts))
    for key in parts:
        assert next(breaks({k:v for k,v in parts.items() if k!=key}))==key
        assert next(breaks({**parts,key:parts[key]+[0,.1,0]}))==key
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    samples = [p for p in routes() if p[1]<-72]
    errors = list(faults(c,tri,samples))
    assert not errors, errors[:6]
    owners = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    lo,hi = tri[:,:,2].min(1),tri[:,:,2].max(1)
    for u,v,y in samples:
        if u or not (111<-v<129 or int(-v)%6==2):
            continue
        mask = (lo<=z+v)&(hi>=z+v)
        strip = tri[mask]
        removed = [i for i in np.unique(owners[mask]) if tags[i] in ('step','deck','quay','head')]
        assert removed and list(faults(c,strip[~np.isin(owners[mask],removed)],[(u,v,y)]))
        obstacle = [x+u,c.b+y+1,z+v]+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
        assert list(faults(c,np.vstack((strip,[obstacle])),[(u,v,y)]))


def test_asile_damage():
    from core.architecture.asile import asile, site, routes, faults, missing_ribs
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'asile':True}))
    assert c.refectory and c.cloister
    asile(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('asile') for b in blocks]
    assert len(tags)>10000 and tags.count('quilt')==96
    ribs = [b for b,t in zip(blocks,tags) if t=='rib']
    assert len(ribs)==3840 and not missing_ribs(ribs)
    for i in range(0,len(ribs),160):
        assert len(missing_ribs(ribs[:i]+ribs[i+1:]))==1
    x,z = site(c)
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(c,tri))
    assert not errors, errors[:6]
    owners = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    lo,hi = tri[:,:,2].min(1),tri[:,:,2].max(1)
    for u,v,y in routes():
        if abs(u) not in (4,9) or not 42<-v<54:
            continue
        mask = (lo<=z+v)&(hi>=z+v)
        strip = tri[mask]
        removed = [i for i in np.unique(owners[mask]) if tags[i]=='step']
        assert removed and list(faults(c,strip[~np.isin(owners[mask],removed)],[(u,v,y)]))
        obstacle = [x+u,c.b+y+1,z+v]+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
        assert list(faults(c,np.vstack((strip,[obstacle])),[(u,v,y)]))


def test_melisse_damage():
    from core.architecture.melisse import melisse, site, routes, faults
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'melisse':True}))
    assert c.refectory and c.cloister
    melisse(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('melisse') for b in blocks]
    assert len(tags)>10000 and tags.count('cot')>=28 and tags.count('flower')==324
    x,z = site(c)
    parts = {tag:b.mesh.bounds-[x,c.b,z] for tag,b in zip(tags,blocks) if isinstance(tag,tuple)}
    def gaps(parts):
        for s in (-1,1):
            for j in range(18):
                for a in (-1,0,1):
                    key = 'flow',s,j,a
                    u = 10*s+a*.4
                    expected = np.array([[u-.2,.45,-13.5-2*j],[u+.2,.67,-11.5-2*j]])
                    if key not in parts or not np.allclose(parts[key],expected):
                        yield key
        for i in range(5):
            for j in range(20):
                for n in range(8):
                    key = 'facet',i,j,n
                    if key not in parts:
                        yield key
    assert not list(gaps(parts))
    for key in list(parts):
        if key[0]=='flow' or key[2]>=0:
            stone = parts.pop(key)
            assert next(gaps(parts))==key
            parts[key] = stone
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(c,tri))
    assert not errors, errors[:6]
    owners = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    lo,hi = tri[:,:,2].min(1),tri[:,:,2].max(1)
    for u,v,y in routes():
        if abs(u)!=14 or not (12<-v<18 or 24<-v<30):
            continue
        mask = (lo<=z+v)&(hi>=z+v)
        strip = tri[mask]
        removed = [i for i in np.unique(owners[mask]) if tags[i]=='step']
        assert removed and list(faults(c,strip[~np.isin(owners[mask],removed)],[(u,v,y)]))
        obstacle = [x+u,c.b+y+1,z+v]+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
        assert list(faults(c,np.vstack((strip,[obstacle])),[(u,v,y)]))


def test_papier_damage():
    from core.architecture.papier import papier, site, routes, faults
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'papier':True}))
    assert c.dormitory and c.cloister
    papier(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('papier') for b in blocks]
    assert len(tags)>10000 and tags.count('sheet')==180
    x,z = site(c)
    parts = {tag:b.mesh.bounds-[x,c.b,z] for tag,b in zip(tags,blocks) if isinstance(tag,tuple)}
    expected = {('race',j,a): np.array([[5.75+a,min(0,j-9),-16-j],
                                         [6.25+a,min(0,j-9)+.54,-15-j]])
                for j in range(43) for a in (-.75,-.25,.25,.75)}
    for key,box in expected.items():
        assert np.allclose(parts[key],box)
        assert not np.allclose(parts[key]+[0,.1,0],box)
    def contacts():
        for i in range(36):
            for s in (-1,1):
                yield ('rim',i,s),('rim',(i+1)%36,s)
                yield ('rim',i,s),('float',i)
                if not i%3:
                    yield ('rim',i,s),('spoke',i,s)
        for i in range(15):
            yield ('axle',i),('axle',i+1)
        for i in range(8):
            yield ('arm',i),('pestle',i)
            yield ('cam',i),('axle',int(1.25+1.2*i))
    def broken():
        for a,b in contacts():
            if a not in parts or b not in parts or (np.maximum(parts[a][0],parts[b][0]) >
                                                    np.minimum(parts[a][1],parts[b][1])+1e-5).any():
                yield a,b
    assert not list(broken())
    for key in set(k for pair in contacts() for k in pair):
        saved = parts.pop(key)
        assert key in next(broken())
        parts[key] = saved
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(c,tri))
    assert not errors, errors[:6]
    owners = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    lo,hi = tri[:,:,2].min(1),tri[:,:,2].max(1)
    for u,v,y in routes():
        if u!=-11 or not (32<-v<36 or 38<-v<42 or 44<-v<48):
            continue
        mask = (lo<=z+v)&(hi>=z+v)
        strip = tri[mask]
        removed = [i for i in np.unique(owners[mask]) if tags[i]=='step']
        assert removed and list(faults(c,strip[~np.isin(owners[mask],removed)],[(u,v,y)]))
        obstacle = [x+u,c.b+y+1,z+v]+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
        assert list(faults(c,np.vstack((strip,[obstacle])),[(u,v,y)]))


def test_ecluse_damage():
    from core.architecture.ecluse import ecluse, site, routes, faults
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',variant='rayonnant',
                               parameters={'ecluse':True}))
    assert c.refectory and c.cloister
    ecluse(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    tags = [b.parameters.get('ecluse') for b in blocks]
    assert len(tags)>10000 and tags.count('corn')==288
    x,z = site(c)
    parts = {tag:b.mesh.bounds-[x,c.b,z] for tag,b in zip(tags,blocks) if isinstance(tag,tuple)}

    def contacts():
        for s in (-1,1):
            yield ('rope',s),('jib',s)
            yield ('rope',s),('runner',s)
            for i in range(8):
                yield ('runner',s),('tray',i)
        for k in range(4):
            for j in range(8):
                for s in (-1,1):
                    yield ('keel',k,j),('wale',k,j,s)
            for j in range(16):
                for i in range(7):
                    yield ('water',k,j,i),('water',k,j,i+1)
                    if k<3:
                        yield ('leaf',k,j,i),('leaf',k,j,i+1)
                if k<3:
                    yield ('water',k,j,0),('leaf',k,j,5)
                    yield ('water',k+1,j,7),('leaf',k,j,1)
    links = {}
    for a,b in contacts():
        links.setdefault(a,[]).append(b)
        links.setdefault(b,[]).append(a)

    def broken(key):
        for neighbor in links[key]:
            if neighbor not in parts or (np.maximum(parts[key][0],parts[neighbor][0]) >
                                         np.minimum(parts[key][1],parts[neighbor][1])+1e-5).any():
                return True
        return False

    assert len(links)==1006 and not any(map(broken,links))
    for key,neighbors in links.items():
        saved = parts.pop(key)
        assert broken(neighbors[0])
        parts[key] = saved
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    errors = list(faults(c,tri))
    assert not errors, errors[:6]
    owners = np.repeat(np.arange(len(tags)),[len(b.mesh.faces) for b in blocks])
    lo,hi = tri[:,:,2].min(1),tri[:,:,2].max(1)
    for u,v,y in routes():
        if not any(16*k-4 < -u < 16*k+4 for k in (1,2,3)):
            continue
        mask = (lo<=z+v)&(hi>=z+v)
        strip = tri[mask]
        removed = [i for i in np.unique(owners[mask]) if tags[i]=='step']
        assert removed and list(faults(c,strip[~np.isin(owners[mask],removed)],[(u,v,y)]))
        obstacle = [x+u,c.b+y+1,z+v]+np.array([[-.1,0,-.1],[.1,0,-.1],[0,0,.1]])
        assert list(faults(c,np.vstack((strip,[obstacle])),[(u,v,y)]))
