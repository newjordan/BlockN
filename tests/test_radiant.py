import numpy as np
from core.architecture.cathedral import ARCHITECT, BuildDocument, BuildRequest, Cathedral
from core.architecture.compiler import compile_document
from core.architecture.radiant import entrances
from scripts.chevet_plates import passage


def bonded(chain):
    return all((np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2).min(axis=1)<1e-5).sum() >= 4
               for a,b in zip(chain,chain[1:]))


def test_chapel_beds_and_access():
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'chapels':True}))
    c.foundation()
    c.apse()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = [b.mesh.bounds for b in blocks]
    assert passage(boxes) and entrances(c,boxes)
    assert not entrances(c, boxes+[np.array([[-.5,.45,29],[.5,2,30]])])
    for bay in (1,3,5):
        parts = [b for b in blocks if b.parameters.get('register')=='radiant' and b.parameters['bay']==bay]
        assert all(b.mesh.is_volume for b in parts)
        arch = [b.mesh for b in parts if b.parameters.get('unit') in ('key','wedge')]
        assert len(arch)==15 and bonded(arch) and not bonded(arch[:7]+arch[8:])
        for i in (1,4,6,9,11,14):
            rib = [b.mesh for b in parts if b.parameters.get('sector')==i]
            assert len(rib)==8 and bonded(rib) and not bonded(rib[:4]+rib[5:])


def test_star_of_the_sea():
    from core.architecture.lady_chapel import faults
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'lady_chapel':True}))
    c.foundation()
    c.apse()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert not list(faults(boxes))
    assert passage(boxes) and entrances(c,boxes)
    rings = {}
    for block in blocks:
        if 'marian' in block.parameters:
            level,j,i = block.parameters['marian']
            assert block.mesh.is_volume
            rings.setdefault((level,j),[]).append(block.mesh)
    assert len(rings)==62
    for chain in rings.values():
        mid = len(chain)//2
        assert bonded(chain) and not bonded(chain[:mid]+chain[mid+1:])
    for s in (-1,1):
        for i in (0,12,24):
            assert list(faults(boxes[[b.parameters.get('confessio')!=(s,i) for b in blocks]]))
    for x,u,y in [(0,-3,1),(3.45,7,1),(-5.85,9,1),(0,19.45,1),(0,21.85,1),
                  (8.5,5,-.5),(-8.5,11,-4),(0,11.6,-4)]:
        p = np.array([x,y+.45,33.992+u])
        assert list(faults([*boxes,[p-.2,p+.2]]))


def test_compass_lodge():
    from core.architecture.masons_lodge import X, Z, faults, lodge
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'masons_lodge':True}))
    c.foundation()
    lodge(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert not list(faults(boxes))
    rings = {}
    for b in blocks:
        if 'lodge_ring' in b.parameters:
            assert b.mesh.is_volume
            rings.setdefault(b.parameters['lodge_ring'],[]).append(b.mesh)
    assert len(rings)==92
    for chain in rings.values():
        mid = len(chain)//2
        assert bonded(chain) and not bonded(chain[:mid]+chain[mid+1:])
    for part in [('step',0),('step',18),('step',35),'landing','spine','flags','yard','link']:
        assert list(faults(boxes[[b.parameters.get('lodge')!=part for b in blocks]]))
    for u,y,v in [(0,1,2),(-4,1,6),(4,1,18),(0,4,2),(0,6.7,2),(0,11,2),
                  (-4.5,8,1),(0,8,8),(-4.5,4.4,-7.25)]:
        p = np.array([X+u,y,Z+v])
        assert list(faults([*boxes,[p-.12,p+.12]]))


def test_lucerna():
    from core.architecture.lucerna import faults
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'great_lantern':True}))
    c.foundation()
    c.transept()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert not list(faults(boxes,c.cross))
    for i in range(1,8,2):
        chain = [b.mesh for b in blocks if b.parameters.get('squinch',(-1,))[0]==i]
        assert len(chain)==17 and all(m.is_volume for m in chain) and bonded(chain)
        assert not bonded(chain[:8]+chain[9:])
    for part in [('rise',0),('rise',63),('rise',159),('landing',0),('landing',9),'walk','return']:
        assert next(faults(boxes[[b.parameters.get('lucerna')!=part for b in blocks]],c.cross),None)
    for x,y,z in [(0,1,7),(10,1,-1),(6.2,1,2),(9,5,.8),(4,31,.6),(-2.9,31,0),
                  (0,31,2.9),(0,22,0),(0,30,0),(0,46,0)]:
        p = np.array([x,y,c.cross+z])
        assert next(faults([*boxes,[p-.2,p+.2]],c.cross),None)


def test_cantoria():
    from core.architecture.cantoria import WEST, faults
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'cantoria':True}))
    c.foundation()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert not list(faults(boxes))
    chains = {}
    for b in blocks:
        if 'galilee_key' in b.parameters:
            chains.setdefault(b.parameters['galilee_key'][:3],[]).append(b.mesh)
    assert len(chains)==64
    for chain in chains.values():
        assert len(chain)==21 and bonded(chain) and all(m.is_volume for m in chain)
        assert not bonded(chain[:10]+chain[11:])
    for part in ['choir','landing',('rank',1,1),('rise',-1,0),('rise',1,19),('rise',1,37)]:
        assert next(faults(boxes[[b.parameters.get('cantoria')!=part for b in blocks]]),None)
    for x,y,v in [(3,1,5),(-3,1,8),(0,1,17),(-7.5,4,9),(7.5,8,2),(0,8,12),(0,17.56,.2)]:
        p = np.array([x,y,WEST+v])
        assert next(faults([*boxes,[p-.2,p+.2]]),None)


def test_aureole():
    from core.architecture.aureole import faults, X
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'treasury':True}))
    c.foundation()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert not list(faults(boxes,c.cross))
    for i in range(12):
        chain = [b.mesh for b in blocks if b.parameters.get('galilee_key',(0,0,-1))[2]==i]
        assert len(chain)==21 and bonded(chain) and all(m.is_volume for m in chain)
        assert not bonded(chain[:10]+chain[11:])
    for part in [('balcony',-1),('balcony',1),('rise',1,0),('rise',-1,12),('rise',1,24),'court']:
        assert next(faults(boxes[[b.parameters.get('treasury')!=part for b in blocks]],c.cross),None)
    for u,y,v in [(0,1,0),(24,1,0),(26,1,1),(27,1,1.5),(30,1,4),(32,1,-4),(34,1,0),
                  (-2,1,3),(2,2,-4.5),(7,5,4.5),(18,6,4.4),(20,6,-4.4)]:
        p = np.array([X+u,y,c.cross+v])
        assert next(faults([*boxes,[p-.2,p+.2]],c.cross),None)


def test_chasuble():
    from core.architecture.chasuble import X, faults, route
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'sacristy':True}))
    c.foundation()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    parts = [b.parameters.get('chasuble') for b in blocks]
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert not list(faults(tri,c.cross))
    for i in range(5):
        fan = [b.mesh for b,p in zip(blocks,parts) if p==('fan',i)]
        assert len(fan)==40 and all(m.is_volume for m in fan)
        for l in range(4):
            chain = fan[l::4]
            assert bonded(chain) and not bonded(chain[:5]+chain[6:])
    path = list(route())
    for j in range(1,33):
        slabs = [b.mesh for b,p in zip(blocks,parts) if p==('rise',j)]
        assert len(slabs)==3 and bonded(slabs) and not bonded(slabs[::2])
        assert all(m.is_volume for m in slabs)
    for part in ('court','library','bridge',('rise',1),('rise',16),('rise',32)):
        damaged = np.concatenate([b.mesh.triangles for b,p in zip(blocks,parts) if p!=part])
        assert next(faults(damaged,c.cross),None),part
    for x,v,y in path[::24]+path[-3:]:
        obstruction = box(extents=[.25,.5,.25]).apply_translation([X+x,y+1,c.cross+v])
        assert next(faults(np.concatenate([tri,obstruction.triangles]),c.cross),None)


def test_requiem():
    from core.architecture.requiem import X, faults, route
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'ossuary':True}))
    c.foundation()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    rings = {}
    for b in blocks:
        if key := b.parameters.get('galilee_key'):
            rings.setdefault(key[:3],[]).append(b.mesh)
    assert len(rings)==96
    for chain in rings.values():
        assert len(chain)==21 and bonded(chain) and all(m.is_volume for m in chain)
        assert not bonded(chain[:10]+chain[11:])
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert not list(faults(tri,c.cross))
    for part in ('chantry',('deck',27),('walk',1),('landing',-1),('step',1,0),('step',-1,12),('step',1,24)):
        damaged = np.concatenate([b.mesh.triangles for b in blocks if b.parameters.get('requiem')!=part])
        assert next(faults(damaged,c.cross),None),part
    for x,v,y in list(route())[::50]:
        obstruction = box(extents=[.25,.5,.25]).apply_translation([X+x,y+1,c.cross+v])
        assert next(faults(np.concatenate([tri,obstruction.triangles]),c.cross),None)


def test_seraph():
    from core.architecture.seraph import X, faults, route
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'organ':True}))
    c.foundation()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    rings, parts = {}, {}
    for b in blocks:
        if key := b.parameters.get('galilee_key'):
            rings.setdefault(key[:3],[]).append(b.mesh)
        parts.setdefault(b.parameters.get('seraph'),[]).append(b.mesh)
    assert len(rings)==80
    for chain in rings.values():
        assert len(chain)==21 and bonded(chain) and all(m.is_volume for m in chain)
        assert not bonded(chain[:10]+chain[11:])
    for s in (-1,1):
        for k in range(3):
            for i in range(13):
                chain = parts['pipe',s,k,i]
                assert bonded(chain) and all(m.is_volume for m in chain)
                assert not bonded(chain[:1]+chain[2:])
                assert np.isclose(chain[-1].bounds[1,1],parts['lip',s,k,i][0].bounds[0,1])
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert not list(faults(tri,c.cross))
    for part in ('link','loft',('landing',1),('pump',-1),('rise',1,0),('rise',-1,15),('rise',1,29)):
        damaged = np.concatenate([b.mesh.triangles for b in blocks if b.parameters.get('seraph')!=part])
        assert next(faults(damaged,c.cross),None),part
    for x,v,y in list(route())[::35]:
        obstruction = box(extents=[.25,.5,.25]).apply_translation([X+x,y+1,c.cross+v])
        assert next(faults(np.concatenate([tri,obstruction.triangles]),c.cross),None)


def test_angelus():
    from core.architecture.angelus import Z, faults, route
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'angelus':True}))
    c.foundation()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    rings, parts = {}, {}
    for b in blocks:
        if key := b.parameters.get('galilee_key'):
            rings.setdefault(key[:3],[]).append(b.mesh)
        parts.setdefault(b.parameters.get('angelus'),[]).append(b.mesh)
    assert len(rings)==20
    for chain in rings.values():
        assert len(chain)==21 and bonded(chain) and not bonded(chain[:10]+chain[11:])
    for s in (-1,1):
        for j in range(8):
            ring = [parts['bell',s,j,i][0] for i in range(16)]
            assert all(m.is_volume for m in ring) and bonded(ring+ring[:1])
            for i in range(16):
                assert not bonded([ring[i-1],ring[(i+1)%16]])
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert not list(faults(tri))
    for part in ('bridge',('landing',1),('deck',-1),('step',1,0),('step',-1,37),('step',1,59)):
        damaged = np.concatenate([b.mesh.triangles for b in blocks if b.parameters.get('angelus')!=part])
        assert next(faults(damaged),None),part
    for x,v,y in list(route())[::32]:
        obstruction = box(extents=[.25,.5,.25]).apply_translation([x,y+1,Z+v])
        assert next(faults(np.concatenate([tri,obstruction.triangles])),None)


def test_aurelia():
    from core.architecture.aurelia import Z, faults, route
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'aurelia':True}))
    c.foundation()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    rings, pitches = {}, {}
    for b in blocks:
        if key := b.parameters.get('galilee_key'):
            rings.setdefault(key[:3],[]).append(b.mesh)
        tag = b.parameters.get('aurelia')
        if tag and tag[0]=='pitch':
            pitches.setdefault(tag[1:4],[]).append(b.mesh)
    assert len(rings)==40 and len(pitches)==108
    for chain in [*rings.values(),*pitches.values()]:
        mid = len(chain)//2
        assert all(m.is_volume for m in chain) and bonded(chain)
        assert not bonded(chain[:mid]+chain[mid+1:])
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert not list(faults(tri))
    for part in ('crypt','lid','altar',('bridge',1),('down',0),('down',19),('up',-1,11)):
        damaged = np.concatenate([b.mesh.triangles for b in blocks if b.parameters.get('aurelia')!=part])
        assert next(faults(damaged),None),part
    for x,v,y in list(route())[::50]:
        obstruction = box(extents=[.25,.5,.25]).apply_translation([x,y+1,Z+v])
        assert next(faults(np.concatenate([tri,obstruction.triangles])),None)
def test_claritas():
    from core.architecture.claritas import Z, faults, route
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'claritas':True}))
    c.foundation(); c.apse()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    rings, pitches = {}, {}
    for b in blocks:
        tag = b.parameters.get('claritas')
        if tag and tag[0]=="key":
            rings.setdefault(tag[1:3],[]).append(b.mesh)
        if tag and tag[0]=="pitch":
            pitches.setdefault(tag[1:3],[]).append(b.mesh)
    assert len(rings)==120 and len(pitches)==32
    for chain in [*rings.values(),*pitches.values()]:
        mid = len(chain)//2
        assert all(m.is_volume for m in chain) and bonded(chain)
        assert not bonded(chain[:mid]+chain[mid+1:])
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert not list(faults(tri))
    for part in ("crypt","landing",("ramp",1,23),("ramp",-1,10),("pave",0,11),("pave",1,5),("pave",-2,7)):
        damaged = np.concatenate([b.mesh.triangles for b in blocks if b.parameters.get('claritas')!=part])
        assert next(faults(damaged),None),part
    for x,v,y in list(route())[::50]:
        obstruction = box(extents=[.25,.5,.25]).apply_translation([x,y+1,Z+v])
        assert next(faults(np.concatenate([tri,obstruction.triangles])),None)


def test_lewis_setters_walk():
    from core.architecture.lewis import faults, route
    from core.architecture.masons_lodge import lodge
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'masons_lodge':True}))
    lodge(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    cap = [[] for _ in range(3)]
    for b in blocks:
        tag = b.parameters.get('lewis')
        if tag:
            assert b.mesh.is_volume,tag
            if tag[0]=='cap':
                cap[tag[1]].append(b.mesh)
    for ring in cap:
        assert len(ring)==12 and bonded(ring+ring[:1])
        for i in range(12):
            broken = ring[:i]+ring[i+1:]
            assert not bonded(broken+broken[:1])
    tri = np.concatenate([b.mesh.triangles for b in blocks])
    assert not list(faults(tri))
    for key in [('span',-1),('span',1),*[('walk',i) for i in range(4)],*[('rise',i) for i in (0,12,24,36,48)]]:
        damaged = np.concatenate([b.mesh.triangles for b in blocks if b.parameters.get('lewis')!=key])
        assert next(faults(damaged),None),key
    for x,z,y in list(route())[::19]:
        wall = box(extents=(.25,.4,.25)).apply_translation([x,y+1,z])
        assert next(faults(np.concatenate([tri,wall.triangles])),None)


def test_parousia():
    from core.architecture.parousia import faults, route
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',variant='rayonnant',detail='concept',parameters={'parousia':True}))
    c.foundation(); c.west()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    rings,braids = {},set()
    for b in blocks:
        if 'order_key' in b.parameters:
            rings.setdefault(b.parameters['order_key'][:2],[]).append(b.mesh)
        if 'braid' in b.parameters:
            braids.add(b.parameters['braid'])
            assert b.mesh.is_volume
    assert len(braids)==160 and len(rings)==9
    for ring in rings.values():
        assert len(ring)==23 and all(m.is_volume for m in ring) and bonded(ring)
        for i in range(1,22):
            assert not bonded(ring[:i]+ring[i+1:])
    local = [b for b in blocks if b.mesh.bounds[0,1]<15 and b.mesh.bounds[0,2]<c.front+10]
    tri = np.concatenate([b.mesh.triangles for b in local])
    assert not list(faults(tri,c.front))
    for key,parts in [('turn',[-1,1]),('bridge',range(7)),('ascent',[(j,i) for j in range(2) for i in (0,9,19)])]:
        for part in parts:
            damaged = np.concatenate([b.mesh.triangles for b in local if b.parameters.get(key)!=part])
            assert next(faults(damaged,c.front),None),(key,part)
    for x,z,y in list(route(c.front))[::29]:
        wall = box(extents=(.25,.4,.25)).apply_translation([x,y+1,z])
        assert next(faults(np.concatenate([tri,wall.triangles]),c.front),None)


def test_feretory():
    from core.architecture.feretory import faults, route
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'feretory':True}))
    c.foundation(); c.apse()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    orders, rings, pitches, ribs = {}, {}, {}, {}
    for b in blocks:
        for name,group in [('order',orders),('wheel_ring',rings),('pitch',pitches),('diagonal',ribs)]:
            if name in b.parameters:
                key = b.parameters[name]
                group.setdefault(key if name=='diagonal' else key[:-1],[]).append(b.mesh)
    assert (len(orders),len(rings),len(pitches),len(ribs))==(8,3,32,18)
    for chain in [*orders.values(),*pitches.values(),*rings.values()]:
        assert all(m.is_volume for m in chain) and bonded(chain)
        for i in range(1,len(chain)-1):
            assert not bonded(chain[:i]+chain[i+1:])
    assert all(len(r)==24 and bonded(r+r[:1]) for r in rings.values())
    assert all(len(r)>1 and all(m.is_volume for m in r) for r in ribs.values())
    local = [b for b in blocks if b.mesh.bounds[1,2]>32 and b.mesh.bounds[0,1]<3]
    tri = np.concatenate([b.mesh.triangles for b in local])
    assert not list(faults(tri))
    for s in (-1,1):
        for kind,parts in [('span',range(4)),('step',(0,12,24))]:
            for i in parts:
                damaged = np.concatenate([b.mesh.triangles for b in local if b.parameters.get('feretory')!=(kind,s,i)])
                assert next(faults(damaged),None),(kind,s,i)
    for x,z,y in list(route())[::39]:
        wall = box(extents=(.25,.4,.25)).apply_translation([x,y+1,z])
        assert next(faults(np.concatenate([tri,wall.triangles])),None)


def test_synod():
    from core.architecture.synod import faults, route
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'synod':True}))
    c.foundation(); c.transept()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    chains, ribs = {}, {}
    for b in blocks:
        if 'curia' in b.parameters:
            chains.setdefault(b.parameters['curia'][:-1],[]).append(b.mesh)
        if 'groin' in b.parameters:
            ribs.setdefault(b.parameters['groin'],[]).append(b.mesh)
    assert len(chains)==21 and len(ribs)==40
    for key,chain in chains.items():
        assert len(chain)==(55 if key[0]=='great' else 23)
        assert bonded(chain) and all(m.is_volume for m in chain)
        for i in range(1,len(chain)-1):
            assert not bonded(chain[:i]+chain[i+1:])
    assert all(len(r)>1 and all(m.is_volume for m in r) for r in ribs.values())
    local = [b for b in blocks if b.mesh.bounds[1,0]>13 and b.mesh.bounds[0,1]<3]
    tri = np.concatenate([b.mesh.triangles for b in local])
    assert not list(faults(tri))
    for tag in [('crossing',i) for i in range(5)]+[('stair',s,i) for s in (-1,1) for i in (0,14,29)]+['cells','pavement']:
        damaged = np.concatenate([b.mesh.triangles for b in local if b.parameters.get('synod')!=tag])
        assert next(faults(damaged),None),tag
    for x,t,y in list(route())[::31]:
        wall = box(extents=(.25,.4,.25)).apply_translation([x,y+1,c.cross+t])
        assert next(faults(np.concatenate([tri,wall.triangles])),None)


def test_loge():
    from core.architecture.loge import extend, faults, route, Z
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'loge':True}))
    c.west(); extend(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    rings, ribs, marks = {}, {}, set()
    for b in blocks:
        for key in ('viaduct','wheel'):
            if key in b.parameters:
                rings.setdefault((key,b.parameters[key][:-1]),[]).append(b.mesh)
        if 'carving' in b.parameters:
            ribs.setdefault(b.parameters['carving'],[]).append(b.mesh)
        if 'scribe' in b.parameters:
            marks.add(b.parameters['scribe'])
    assert (len(rings),len(ribs),len(marks))==(20,30,22)
    assert all(len(r)>1 and all(m.is_volume for m in r) for r in ribs.values())
    for (kind,_),chain in rings.items():
        loop = kind=='wheel'
        assert len(chain)==(48 if loop else 47) and all(m.is_volume for m in chain)
        assert bonded(chain+chain[:int(loop)])
        for i in range(0 if loop else 1,len(chain) if loop else len(chain)-1):
            broken = chain[:i]+chain[i+1:]
            assert not bonded(broken+broken[:int(loop)])
    local = [b for b in blocks if b.mesh.bounds[0,1]<15.5 and b.mesh.bounds[1,0]>8]
    tri = np.concatenate([b.mesh.triangles for b in local])
    assert not list(faults(tri))
    for tag in [('road',i) for i in range(4)]+[('step',i) for i in (0,32,64)]+['yard','plaster','tower','head','bottom']:
        damaged = np.concatenate([b.mesh.triangles for b in local if b.parameters.get('loge')!=tag])
        assert next(faults(damaged),None),tag
    for x,t,y in list(route())[::29]:
        wall = box(extents=(.25,.4,.25)).apply_translation([x,y+1,Z+t])
        assert next(faults(np.concatenate([tri,wall.triangles])),None)


def test_mortuaire():
    from core.architecture.mortuaire import faults, route
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'mortuaire':True}))
    c.foundation(); c.apse()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    rings,orders,seals = {},{},set()
    for b in blocks:
        for name,group in [('stone_ring',rings),('crossing',orders)]:
            if name in b.parameters:
                group.setdefault(b.parameters[name][:-1],[]).append(b.mesh)
        if 'seal' in b.parameters:
            seals.add(b.parameters['seal'])
    assert (len(rings),len(orders),len(seals)) == (73,12,576)
    for loop,chains in [(True,rings),(False,orders)]:
        for chain in chains.values():
            assert all(m.is_volume for m in chain) and bonded(chain+chain[:int(loop)])
            for i in range(int(not loop),len(chain)-int(not loop)):
                left,right = chain[i-1],chain[(i+1)%len(chain)]
                assert not bonded([left,right])
    local = [b for b in blocks if b.mesh.bounds[1,2]>32 and b.mesh.bounds[0,1]<2.5]
    tri = np.concatenate([b.mesh.triangles for b in local])
    assert not list(faults(tri))
    for tag in [('road',j) for j in range(3)]+[('step',j,i) for j in range(3) for i in (0,5,9)]:
        damaged = np.concatenate([b.mesh.triangles for b in local if b.parameters.get('mortuaire')!=tag])
        assert next(faults(damaged),None),tag
    for x,z,y in list(route())[::47]:
        wall = box(extents=(.25,.4,.25)).apply_translation([x,y-4.55,z])
        assert next(faults(np.concatenate([tri,wall.triangles])),None)


def test_pontcharite_damage():
    from core.architecture.pontcharite import extend, faults, route, Z
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'pontcharite':True}))
    c.west(); extend(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    orders, ribs, cells, pillows = {}, {}, set(), set()
    for b in blocks:
        p = b.parameters
        if 'stream' in p:
            orders.setdefault(p['stream'][:-1],[]).append(b.mesh)
        if 'hospital' in p:
            ribs.setdefault(p['hospital'],[]).append(b.mesh)
        if 'cell' in p:
            cells.add(p['cell'])
        if p.get('charite')=='pillow':
            pillows.add(tuple(b.mesh.bounds.mean(0)))
    assert (len(orders),len(ribs),len(cells),len(pillows))==(80,24,12,76)
    assert all(len(r)>1 and all(m.is_volume for m in r) for r in ribs.values())
    for chain in orders.values():
        assert len(chain)==63 and all(m.is_volume for m in chain) and bonded(chain)
        for i in range(1,62):
            assert not bonded([chain[i-1],chain[i+1]])
    local = [b for b in blocks if b.mesh.bounds[0,1]<15.5 and b.mesh.bounds[1,0]>8]
    tri = np.concatenate([b.mesh.triangles for b in local])
    assert not list(faults(tri))
    tags = ['deck','landing','terrace','porch','tower'] + [('road',i) for i in range(3)]
    tags += [('ward',s,x) for s in (-1,1) for x in range(42,90,12)]
    for tag in tags:
        damaged = np.concatenate([b.mesh.triangles for b in local if b.parameters.get('charite')!=tag])
        assert next(faults(damaged),None),tag
    for x,t,y in list(route())[::32]:
        wall = box(extents=(.25,.4,.25)).apply_translation([x,y+1,Z+t])
        assert next(faults(np.concatenate([tri,wall.triangles])),None)
    from core.architecture.stone_routes import blocked
    steps = [b for b in local if b.parameters.get('charite') in [('rise',i) for i in range(60)]]
    for i in range(60):
        damaged = np.concatenate([b.mesh.triangles for b in steps if b.parameters['charite']!=('rise',i)])
        assert list(blocked(damaged,[(42.2+.4*i,Z,13.25-.2*i)]))


def test_chasse_damage():
    from core.architecture.chasse import faults, route, level, polar, STEP
    from core.architecture.stone_routes import blocked
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'chasse':True}))
    c.foundation(); c.apse()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    rings, treads, chests = {}, {}, set()
    for b in blocks:
        key = b.parameters.get('chasse')
        if not isinstance(key,tuple):
            continue
        if isinstance(key[0],tuple):
            rings.setdefault(key[0],[]).append(b.mesh)
        elif key[0]=='rise':
            treads.setdefault(key[1],[]).append(b.mesh)
        elif key[0]=='chest':
            chests.add(key[1:])
    assert (len(rings),len(treads),len(chests))==(84,128,384)
    for chain in rings.values():
        assert all(m.is_volume for m in chain) and bonded(chain+chain[:1])
        for i in range(len(chain)):
            assert not bonded([chain[i-1],chain[(i+1)%len(chain)]])
    assert not list(faults(np.concatenate([b.mesh.triangles for b in blocks])))
    for i,leaves in treads.items():
        assert len(leaves)==3 and all(m.is_volume for m in leaves)
        assert 0 <= round(level(i)-level(i+1),4) <= .15
        tri = np.array([m.triangles for m in leaves])+[0,17.55,0]
        samples = [(*polar(np.pi+(i-1.5)*STEP,r),level(i)) for r in (7.8,9,10.1)]
        for j,(x,z,y) in enumerate(samples):
            damaged = np.concatenate(np.delete(tri,j,axis=0))
            assert [hit[:3] for hit in blocked(damaged,samples)]==[(x,z,y)]
        wall = box(extents=(.25,.4,.25)).apply_translation([x,y+1,z])
        assert next(blocked(np.concatenate([*tri,wall.triangles]),samples),None)
    deck = [b for b in blocks if b.mesh.bounds[1,2]>32 and b.mesh.bounds[0,2]<59]
    for j in range(5):
        damaged = np.concatenate([b.mesh.triangles for b in deck if b.parameters.get('chasse')!=('deck',j)])
        assert next(blocked(damaged,[(0,36.5+5*j,.45)]),None)


def test_cierges_damage():
    from core.architecture.cierges import extend, faults, Z, F
    from core.architecture.stone_routes import blocked
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'cierges':True}))
    assert c.framed
    c.west(); extend(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    chains, ribs, slings, bridles = {}, {}, {}, set()
    for b in blocks:
        p = b.parameters
        for tag,group in [('hoop',chains),('dipper',ribs),('sling',slings)]:
            if tag in p:
                group.setdefault(p[tag],[]).append(b.mesh)
        if 'bridle' in p:
            bridles.add(p['bridle'])
    assert (len(chains),len(ribs),len(slings),len(bridles))==(50,60,4,32)
    for tag,chain in chains.items():
        assert len(chain)==(32 if tag[0]=='crown' else 20)
        assert all(m.is_volume for m in chain) and bonded(chain+[chain[0]])
        for i in range(len(chain)):
            assert not bonded([chain[i-2],chain[i]])
    for group in (ribs,slings):
        for chain in group.values():
            assert len(chain)>1 and all(m.is_volume for m in chain)
    local = [b for b in blocks if b.mesh.bounds[0,1]<24.5 and b.mesh.bounds[1,0]>8]
    tri = np.concatenate([b.mesh.triangles for b in local])
    assert not list(faults(tri))
    for tag in ['tower',('road',1),('deck',39,0),('loft',69,0),('rest',1,1),('rest',-1,2)]:
        damaged = np.concatenate([b.mesh.triangles for b in local if b.parameters.get('wax')!=tag])
        assert next(faults(damaged),None),tag
    for s in (-1,1):
        for j in range(3):
            for i in range(15):
                x,z,y = 42.16+6*j+.32*i,Z+12*s,F+3*j+.2*(i+1)
                near = [b for b in local if b.parameters.get('wax')==('step',s,j,i)]
                tread = np.concatenate([b.mesh.triangles for b in near])
                sample = [(x,z,y)]
                assert not list(blocked(tread,sample))
                assert list(blocked(tread[tread[:,:,1].max(1)<y-.01],sample))
                wall = box(extents=(.2,.4,.2)).apply_translation([x,y+1,z])
                assert list(blocked(np.concatenate([tread,wall.triangles]),sample))


def test_carriere_damage():
    from core.architecture.carriere import extend, faults, STATIONS, F, Z
    from core.architecture.stone_routes import blocked
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'carriere':True}))
    c.west(); extend(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    wheels, beds, ribs = {}, {}, {}
    local = []
    for b in blocks:
        for key,group in [('wheel',wheels),('quarry',beds),('groin',ribs)]:
            if key in b.parameters:
                group.setdefault(b.parameters[key],[]).append(b.mesh)
        if b.mesh.bounds[1,0]>8 and b.mesh.bounds[0,1]<16:
            local.append(b)
    assert len(ribs)==24 and len(wheels)==4
    for ring in wheels.values():
        assert len(ring)==16 and bonded(ring+[ring[0]])
        for i in range(16):
            assert not bonded([ring[i-2],ring[i]])
        assert np.isclose(min(m.bounds[0,1] for m in ring),22.68)
    for s in (-1,1):
        rails = [m for x in STATIONS[:-1] for m in beds['rail',x,s]]
        spans = sorted((m.bounds[0,0],m.bounds[1,0]) for m in rails if np.isclose(m.bounds[1,1],22.68))
        def continuous(parts):
            return np.allclose([12]+[b for a,b in parts],[a for a,b in parts]+[96])
        assert continuous(spans)
        for i in range(len(spans)):
            assert not continuous(spans[:i]+spans[i+1:])
    def road(missing=None):
        return np.concatenate([b.mesh.triangles for b in local if b.parameters.get('quarry','')!=missing])
    assert not list(faults(road()))
    for key in ['tower',('road',1),('deck',48,0),('lip',60),('rest',90),('bench',72,-1)]:
        assert next(faults(road(key)),None),key
    for x in range(60,96,6):
        for i in range(10):
            q,y = x+1.18+.36*i,F-(x-60)/3-.2*(i+1)
            tri = np.concatenate([m.triangles for m in beds['step',x,i]])
            sample = [(q,Z,y)]
            assert not list(blocked(tri,sample))
            assert list(blocked(tri[tri[:,:,1].max(1)<y-.01],sample))
            wall = box(extents=(.2,.5,.2)).apply_translation([q,y+1,Z])
            assert list(blocked(np.concatenate([tri,wall.triangles]),sample))


def test_airain_damage():
    from core.architecture.airain import extend, faults, route, Z
    from core.architecture.stone_routes import blocked
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'airain':True}))
    assert c.openwork
    c.west(); extend(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    rings, ribs, beds = {}, {}, {}
    local = []
    for b in blocks:
        for key,group in [('casting',rings),('air_rib',ribs),('airain',beds)]:
            if key in b.parameters:
                group.setdefault(b.parameters[key],[]).append(b.mesh)
        if b.mesh.bounds[1,0]>8 and b.mesh.bounds[0,1]<16:
            local.append(b)
    assert len(rings)==300 and len(ribs)==48
    for ring in rings.values():
        assert len(ring)==24 and bonded(ring+[ring[0]])
        for i in range(24):
            assert not bonded([ring[i-2],ring[i]])
    for n in range(8):
        for s in (-1,1):
            floor = max(m.bounds[1,1] for m in beds['pit',n,s])
            lip = rings[31.6+6*n,s*6,0,0]
            assert all(np.isclose(m.bounds[0,1],floor) for m in lip)
    def road(missing=None):
        return np.concatenate([b.mesh.triangles for b in local if b.parameters.get('airain','')!=missing])
    assert not list(faults(road()))
    for key in ['tower',('road',1),('landing',3),('apron',6,-1),('apron',0,1),'exit']:
        assert next(faults(road(key)),None),key
    steps = [(x,Z,y) for x,t,y in route() if 28<x<76 and (x-28)%6>3.6]
    assert len(steps)==48
    for j,(x,z,y) in enumerate(steps):
        tri = np.concatenate([m.triangles for m in beds['step',j//6,j%6]])
        sample = [(x,z,y)]
        assert not list(blocked(tri,sample))
        assert list(blocked(tri[tri[:,:,1].max(1)<y-.01],sample))
        wall = box(extents=(.2,.5,.2)).apply_translation([x,y+1,z])
        assert list(blocked(np.concatenate([tri,wall.triangles]),sample))


def test_sacre_damage():
    from core.architecture.sacre import extend, faults, route, Z
    from core.architecture.stone_routes import blocked
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'sacre':True}))
    assert c.openwork
    c.west(); extend(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    rings, beds, local = {}, {}, []
    for b in blocks:
        p = b.parameters
        if 'royal' in p:
            n,t,i = p['royal']
            rings.setdefault((n,t),{})[i] = b.mesh
        if 'sacre' in p:
            beds.setdefault(p['sacre'],[]).append(b.mesh)
        if b.mesh.bounds[1,0]>8 and b.mesh.bounds[0,1]<21:
            local.append(b)
    assert len(rings)==16
    for ring in rings.values():
        chain = [ring[i] for i in range(31)]
        assert bonded(chain) and not bonded(chain[:15]+chain[16:])
    def road(missing=None):
        return np.concatenate([b.mesh.triangles for b in local if b.parameters.get('sacre','')!=missing])
    assert not list(faults(road()))
    for key in ['tower',('road',0),'dais',('walk',1),('loft',-1,0,23),('turn',-1),('rest',2),'square']:
        assert next(faults(road(key)),None),key
    steps = [key for key in beds if key[0] in ('rise','choir')]
    assert len(steps)==114
    for key in steps:
        tri = np.concatenate([m.triangles for m in beds[key]])
        x,y,z = tri.mean((0,1))
        y = tri[:,:,1].max()
        sample = [(x,z,y)]
        assert not list(blocked(tri,sample))
        assert list(blocked(tri[tri[:,:,1].max(1)<y-.01],sample))
        wall = box(extents=(.2,.5,.2)).apply_translation([x,y+1,z])
        assert list(blocked(np.concatenate([tri,wall.triangles]),sample))


def test_pardon_procession_damage():
    from core.architecture.pardon import extend, faults, route, N, Z
    from core.architecture.stone_routes import blocked
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'pardon':True}))
    assert c.openwork
    c.west(); extend(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    local, grades, arches = [], {}, {}
    for block in blocks:
        p, mesh = block.parameters, block.mesh
        key = p.get('pardon','')
        if key and key[0]=='grade':
            assert mesh.is_volume
            grades[key[1:]] = mesh
        if 'viaduct' in p:
            j,t,i = p['viaduct']
            arches.setdefault((j,t),{})[i] = mesh
        if mesh.bounds[1,0]>8 and mesh.bounds[0,1]<16:
            local.append((key,mesh.triangles))
    assert len(arches)==8
    for arch in arches.values():
        chain = [arch[i] for i in range(47)]
        assert bonded(chain) and not bonded(chain[:23]+chain[24:])

    def road(missing=None):
        return np.concatenate([tri for key,tri in local if key!=missing])
    assert not list(faults(road()))
    for key in ('tower',('road',0),('road',1),('choir',4),('choir',13),('choir',17)):
        assert next(faults(road(key)),None),key
    assert len(grades)==10*N
    samples = iter(list(route())[86:])
    for s in (-1,1):
        for j in range(5):
            assert bonded([grades[s,i,j] for i in range(N)])
        for i in range(N):
            row = [grades[s,i,j] for j in range(5)]
            assert bonded(row)
            tri = np.concatenate([m.triangles for m in row])
            for j in (1,2,3):
                x,t,y = next(samples)
                sample = [(x,Z+t,y)]
                assert not list(blocked(tri,sample))
                assert list(blocked(np.concatenate([m.triangles for m in row if m is not row[j]]),sample))
                wall = box(extents=(.2,.5,.2)).apply_translation([x,y+1,Z+t])
                assert list(blocked(np.concatenate([tri,wall.triangles]),sample))


def test_orgue_wind_bridge_damage():
    from core.architecture.orgue import extend, faults, Z
    from core.architecture.stone_routes import blocked
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'orgue':True}))
    assert c.openwork
    c.west(); extend(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    rings, steps, pipes, leaves, pedals, local = {}, {}, {}, set(), set(), []
    for b in blocks:
        p, m = b.parameters, b.mesh
        tag = p.get('orgue','')
        if 'galilee_key' in p:
            x,y,j,i = p['galilee_key']
            rings.setdefault((x,y,j),{})[i] = m
        if 'pipe' in p:
            pipes.setdefault(p['pipe'],[]).append(m)
        if 'leaf' in p:
            leaves.add(p['leaf'])
        if 'treadle' in p:
            pedals.add(p['treadle'])
        if tag and tag[0]=='step':
            steps.setdefault(tag,[]).append(m)
        if m.bounds[0,1]<16:
            local.append((tag,m.triangles))
    assert len(rings)==120 and len(pipes)==99
    assert pedals=={(s,i) for s in (-1,1) for i in range(3)}
    assert leaves=={(*key,j) for key in pedals for j in range(7)}
    for ring in rings.values():
        chain = [ring[i] for i in range(21)]
        assert bonded(chain) and not bonded(chain[:10]+chain[11:])
    for (j,k), drums in pipes.items():
        bounds = sorted((m.bounds[0,1],m.bounds[1,1]) for m in drums)
        assert np.isclose(bounds[0][0],14.3+.85*j)
        assert all(np.isclose(a[1],b[0]) for a,b in zip(bounds,bounds[1:]))
    def road(missing=None):
        return np.concatenate([tri for key,tri in local if key!=missing])
    assert not list(faults(road()))
    for key in ('bridge','pave',('tower',1),('tower',-1),('gallery',1),('gallery',-1)):
        assert next(faults(road(key)),None),key
    assert len(steps)==130
    for (_,s,i), meshes in steps.items():
        tri = np.concatenate([m.triangles for m in meshes])
        x,z,y = s*9,Z-15.175-.35*i,13.45-.2*i
        sample = [(x,z,y)]
        assert not list(blocked(tri,sample))
        assert list(blocked(tri[tri[:,:,1].max(1)<y-.01],sample))
        wall = box(extents=(.2,.5,.2)).apply_translation([x,y+1,z])
        assert list(blocked(np.concatenate([tri,wall.triangles]),sample))


def test_havre_bridge_and_slip_damage():
    from core.architecture.havre import faults, route
    from core.architecture.stone_routes import blocked
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'havre':True}))
    c.foundation(); c.apse()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    rings, parts, road = {}, {}, []
    for b in blocks:
        m,p = b.mesh,b.parameters
        if 'galilee_key' in p:
            key = p['galilee_key']
            rings.setdefault(key[:-1],{})[key[-1]] = m
        tag = p.get('havre','')
        if tag:
            parts.setdefault(tag,[]).append(m)
        if m.bounds[0,1]<2.5 and m.bounds[1,2]>32:
            road.append((tag,m.triangles))
    assert len(rings)==96
    for ring in rings.values():
        chain = [ring[i] for i in range(21)]
        assert bonded(chain) and not bonded(chain[:10]+chain[11:])
    assert len([k for k in parts if k[0]=='rough'])==216
    for s in (-1,1):
        for x in (3.25,4.85):
            chain = [m for i in range(32) for m in parts['rim',s,x,i]]
            assert bonded(chain+chain[:1])
            for i in range(len(chain)):
                assert not bonded([chain[i-1],chain[(i+1)%len(chain)]])
    tri = np.concatenate([t for _,t in road])
    assert not list(faults(tri))
    for key in ['link','bridge',*(('yard',i) for i in range(3))]:
        assert next(faults(np.concatenate([t for k,t in road if k!=key])),None)
    for x,z,y in route():
        if not (z>94 or 58<z<94 and (z-58)%12<4):
            continue
        y += 11
        sample = [(x,z,y)]
        local = tri[(abs(tri[:,:,0]-x).min(1)<3)&(abs(tri[:,:,2]-z).min(1)<2)] + [0,11,0]
        assert not list(blocked(local,sample))
        assert list(blocked(local[local[:,:,1].max(1)<y-.06],sample))
        wall = box(extents=(.3,.4,.3)).apply_translation([x,y+1,z])
        assert list(blocked(np.concatenate([local,wall.triangles]),sample))


def test_vigiles_processions_and_crown_damage():
    from core.architecture.vigiles import faults, route
    from core.architecture.stone_routes import blocked
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'vigiles':True}))
    c.foundation(); c.apse()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    rings, belts, road, lids = {}, {}, [], set()
    for b in blocks:
        m,p = b.mesh,b.parameters
        if 'galilee_key' in p:
            key = p['galilee_key']
            rings.setdefault((key[1],round(m.bounds[0,2],2)),{})[key[-1]] = m
        k = p.get('vigiles','')
        if isinstance(k,tuple):
            if k[0]=='lid':
                lids.add(k)
            if isinstance(k[0],tuple) and k[0][0]=='belt':
                belts.setdefault(k[0],{})[k[1]] = m
        if m.bounds[0,1]<2.5 and m.bounds[1,2]>32:
            road.append((k,m.triangles))
    assert len(lids)==84 and len(rings)==136 and len(belts)==9
    for ring in rings.values():
        chain = [ring[i] for i in range(21)]
        assert bonded(chain) and not bonded(chain[:10]+chain[11:])
    for ring in belts.values():
        chain = [ring[i] for i in range(64)]
        assert bonded(chain+chain[:1])
        for i in range(64):
            assert not bonded([chain[i-1],chain[(i+1)%64]])
    tri = np.concatenate([t for _,t in road])
    assert not list(faults(tri))
    for key in ('link','landing','walk','garth','overpass','raft','upper'):
        assert next(faults(np.concatenate([t for k,t in road if k!=key])),None)
    for x,z,y in route():
        if abs(x)!=10 or not 38<z<56:
            continue
        sample = [(x,z,y+11)]
        local = tri[(abs(tri[:,:,0]-x).min(1)<3)&(abs(tri[:,:,2]-z).min(1)<2)] + [0,11,0]
        assert not list(blocked(local,sample))
        assert list(blocked(local[local[:,:,1].max(1)<y+10.94],sample))
        wall = box(extents=(.3,.4,.3)).apply_translation([x,y+12,z])
        assert list(blocked(np.concatenate([local,wall.triangles]),sample))


def test_vitrail_lehrs_glazing_and_panel_bridge_damage():
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'vitrail':True}))
    c.foundation(); c.apse()
    # The plate verifier exercises the full scene. Compile just the bond
    # chains and the vertical pavement stacks needed for damage injection.
    def relevant(p):
        x,y,z = p.position
        w,h,d = p.dimensions
        return (p.id==c.root or 'galilee_key' in p.parameters or 'quarry' in p.parameters
                or abs(x)<=w/2+.01 and z+d/2>24 and y-h/2<18)
    selected = [p for p in c.placements if relevant(p)]
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,selected)).scene.blocks
    rings, panels, road = {}, {}, []
    for b in blocks:
        m,p = b.mesh,b.parameters
        if 'galilee_key' in p:
            x,y,j,i = p['galilee_key']
            rings.setdefault((x,y,round(m.bounds[0,2],2)),{})[i] = m
        if 'quarry' in p:
            key,j,i = p['quarry']
            panels.setdefault((key,j),{})[i] = m
        if m.bounds[1,2]>24 and m.bounds[0,1]<18:
            road.append((p.get('vitrail'),m.triangles))
    assert len(panels)==39 and len(rings)==320
    for ring in rings.values():
        chain = [ring[i] for i in range(21)]
        assert bonded(chain) and not bonded(chain[:10]+chain[11:])
    for ring in panels.values():
        chain = [ring[i] for i in range(16)]
        assert bonded(chain+chain[:1])
        for i in range(16):
            assert not bonded([chain[i-1],chain[(i+1)%16]])
    tri = np.concatenate([t for _,t in road])
    from core.architecture.stone_routes import blocked
    keys = ['low','high','hall','nose',*(('yard',j) for j in range(3))]
    samples = [(0,39,.45),(0,39,15.75),(0,66,.45),(0,28,15.75),
               *((0,90+12*j,-1.55-2*j) for j in range(3))]
    for j in range(3):
        for i in range(10):
            keys.append(('step',j,i))
            samples.append((0,82.2+12*j+.4*i,.45-2*j-.2*(i+1)))
    lo, hi = tri.min(1), tri.max(1)
    ids = np.repeat([keys.index(k) if k in keys else -1 for k,t in road], [len(t) for k,t in road])
    for i,(x,z,y) in enumerate(samples):
        mask = (lo[:,0]<=x+.01)&(hi[:,0]>=x-.01)&(lo[:,2]<=z+.01)&(hi[:,2]>=z-.01)
        local = tri[mask]+[0,11,0]
        point = [(x,z,y+11)]
        assert not list(blocked(local,point))
        assert list(blocked(local[ids[mask]!=i],point))
        wall = box(extents=(.3,.4,.3)).apply_translation([x,y+12,z])
        assert list(blocked(np.concatenate([local,wall.triangles]),point))


def test_orfevre_three_bridges_and_crypt_damage():
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'orfevre':True}))
    c.foundation(); c.apse()
    # The plate verifier exercises the full scene. Compile just the bond
    # chains and the vertical pavement stacks needed for damage injection.
    def relevant(p):
        x,y,z = p.position
        w,h,d = p.dimensions
        return (p.id==c.root or 'galilee_key' in p.parameters
                or min(abs(x-a) for a in (-12,0,12))<=w/2+.01 and z+d/2>24 and y-h/2<18)
    selected = [p for p in c.placements if relevant(p)]
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,selected)).scene.blocks
    rings, road = {}, []
    for b in blocks:
        m,p = b.mesh,b.parameters
        if 'galilee_key' in p:
            x,y,j,i = p['galilee_key']
            rings.setdefault((x,y,round(m.bounds[0,2],2)),{})[i] = m
        if m.bounds[1,2]>24 and m.bounds[0,1]<18:
            road.append((p.get('orfevre'),m.triangles))
    assert len(rings)==312
    for ring in rings.values():
        chain = [ring[i] for i in range(21)]
        assert bonded(chain) and not bonded(chain[:10]+chain[11:])
    tri = np.concatenate([t for _,t in road])
    from core.architecture.stone_routes import blocked
    keys = ['road','nose',('cross',36),('cross',44)]
    samples = [(0,54,.45),(0,28,15.75),(0,36,15.75),(0,44,15.75)]
    for x in (-12,0,12):
        keys.extend([('bridge',x),('crypt',x),('hall',x)])
        samples.extend([(x,56,15.75),(x,72,.45),(x,72,15.75)])
        if x:
            keys.append(('return',x//12))
            samples.append((x,40,15.75))
    lo, hi = tri.min(1), tri.max(1)
    ids = np.repeat([keys.index(k) if k in keys else -1 for k,t in road], [len(t) for k,t in road])
    for i,(x,z,y) in enumerate(samples):
        mask = (lo[:,0]<=x+.01)&(hi[:,0]>=x-.01)&(lo[:,2]<=z+.01)&(hi[:,2]>=z-.01)
        local = tri[mask]+[0,11,0]
        point = [(x,z,y+11)]
        assert not list(blocked(local,point))
        assert list(blocked(local[ids[mask]!=i],point))
        wall = box(extents=(.3,.4,.3)).apply_translation([x,y+12,z])
        assert list(blocked(np.concatenate([local,wall.triangles]),point))


def test_soufflet_wind_houses_and_processional_loft_damage():
    from core.architecture.soufflet import extend, flights, Z
    from core.architecture.stone_routes import blocked
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'soufflet':True}))
    assert c.openwork
    extend(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    rings, ranks, folds, paving = {}, {}, set(), {}
    for b in blocks:
        p,m = b.parameters,b.mesh
        if 'galilee_key' in p:
            x,y,j,i = p['galilee_key']
            rings.setdefault((x,y,j),{})[i] = m
        if 'rank' in p:
            ranks.setdefault(p['rank'],[]).append(m.bounds[:,1])
        if 'fold' in p:
            folds.add(p['fold'])
        if 'soufflet' in p:
            paving.setdefault(p['soufflet'],[]).append(m.triangles)
    assert len(rings)==216 and len(ranks)==35
    assert folds=={(s,j,k,i) for s in (-1,1) for j in range(3) for k in range(4) for i in range(9)}
    for ring in rings.values():
        chain = [ring[i] for i in range(21)]
        assert bonded(chain) and not bonded(chain[:10]+chain[11:])
    for (bank,k), drums in ranks.items():
        lo,hi = np.array(sorted(drums,key=lambda d:d[0])).T
        assert np.isclose(lo[0],14.45 if bank else 17.13)
        assert np.allclose(lo[1:],hi[:-1])
        assert np.isclose(hi[-1]-lo[0],(9,7,10)[abs(bank)]-.54*abs(k))
    for s in (-1,1):
        for j,a,y,n in flights():
            for i in range(n):
                x,z,h = s*(a+12-.26*n+.13+.26*i),Z-10,y-.2*(i+1)
                tri = np.concatenate(paving['step',s,j,i])
                point = [(x,z,h)]
                assert not list(blocked(tri,point))
                assert list(blocked(tri[tri[:,:,1].max(1)<h-.01],point))
                wall = box(extents=(.2,.4,.2)).apply_translation([x,h+1,z])
                assert list(blocked(np.concatenate([tri,wall.triangles]),point))


def test_epure_quarry_railway_and_gallery_damage():
    from core.architecture.epure import extend, steps, DECK, Z
    from core.architecture.stone_routes import blocked
    from trimesh.creation import box
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'epure':True}))
    assert c.high_walk and c.openwork
    extend(c)
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    chains, paving = {}, {}
    for b in blocks:
        p = b.parameters
        for key in ('track','bogie','foil','galilee_key'):
            if key in p:
                *group,i = p[key]
                chains.setdefault((key,*group),{})[i] = b.mesh
        if 'epure' in p:
            paving.setdefault(p['epure'],[]).append(b.mesh.triangles)
    for key,n,length in [('track',3,50),('bogie',4,16),('foil',7,48),('galilee_key',96,21)]:
        groups = [g for k,g in chains.items() if k[0]==key]
        assert len(groups)==n
        for group in groups:
            chain = [group[i] for i in range(length)]
            assert bonded(chain)
            for i in range(1,length-1):
                assert not bonded([chain[i-1],chain[i+1]])
    samples = [(('stair',i),-u,Z+2,y) for i,u,y in steps()]
    samples += [(('gallery',s,i),-23.11-.22*i,Z+s*6.8,DECK+(i+1)*7.55/40)
                for s in (-1,1) for i in range(40)]
    for tag,x,z,y in samples:
        tri = np.concatenate(paving[tag])
        point = [(x,z,y)]
        assert not list(blocked(tri,point))
        assert list(blocked(tri[tri[:,:,1].max(1)<y-.01],point))
        wall = box(extents=(.2,.4,.2)).apply_translation([x,y+1,z])
        assert list(blocked(np.concatenate([tri,wall.triangles]),point))
