from core.architecture import BuildRequest
from core.architecture.ottoman import Mosque, avlu_clear, intact_sails, rule_checks, _lo, _hi


def test_imperial_sails():
    request = BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                           width=42, height=60, depth=72, bays=20)
    m = Mosque(request)
    document = m.compose()
    shell = [p for p in document.placements if p.role == 'sail']
    assert len(shell) == 17*81 and intact_sails(shell)
    for k in range(40, len(shell), 81):
        assert not intact_sails(shell[:k]+shell[k+1:])
    boxes = [(_lo(p), _hi(p)) for p in document.placements]
    assert len(boxes) >= 10000 and avlu_clear(m, boxes)
    for x,z in [(0,m.z0),(0,m.zc),(-12,-20),(12,-20),(4.4,-17),(-4.4,-17)]:
        assert not avlu_clear(m, [*boxes, [[x,.3,z],[x+.3,2,z+.3]]])
    for name, ok, *_ in rule_checks(document, m.form):
        assert ok, name


def test_hammam():
    from core.architecture.imperial_baths import clear, intact
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'hammam':True}))
    ps = m.compose().placements
    assert intact(ps)
    for p in (next(p for p in ps if p.role=='flue' and p.parameters.get('keystone')),
              next(p for p in ps if p.parameters.get('shell')==(14,3,16))):
        assert not intact([q for q in ps if q is not p])
    boxes = [(_lo(p),_hi(p)) for p in ps]
    assert clear(-35, boxes)
    for u,y,z in [(0,1,-7),(0,1,7),(3.5,1,14),(0,13,14),(-5,-1,0),(5,-1,20)]:
        assert not clear(-35,[*boxes,[[u-35,y+2,z],[u-34.8,y+2.2,z+.2]]])


def test_muezzin():
    from core.architecture.muezzin import intact, clear
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'muezzin':True}))
    doc = m.compose()
    ps = doc.placements
    for name, ok, *_ in rule_checks(doc, m.form):
        assert ok, name
    for tag in ('tread','guard','corbel','landing','newel','basin'):
        p = next(p for p in ps if tag in p.parameters)
        assert not intact([q for q in ps if q is not p])
    boxes = [(_lo(p),_hi(p)) for p in ps]
    assert clear(m,boxes) and avlu_clear(m,boxes)
    for x,z in m.minaret_places()[:2]:
        for u,y,v in [(3,1,0),(0,4,-1),(0,1.9,1),(2,25,0),(0,37,2.9)]:
            if x>0: v = -v
            a = x-u if x>0 else x+u
            assert not clear(m,[*boxes,[[a-.25,y,z+v-.25],[a+.25,y+.4,z+v+.25]]])


def test_stokehouse():
    from core.architecture.imperial_baths import clear, service_clear, service_intact
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'kiln':True}))
    doc = m.compose()
    ps = doc.placements
    assert service_intact(ps)
    for key in ('steam.gate','steam.turn','steam.walk.4','stoke.roof.0.5',
                'stoke.cross.-2.2.5','stoke.throat.5'):
        assert not service_intact([p for p in ps if not (p.parameters.get('keystone')
                                  and p.parameters.get('opening_id') == key)])
    assert not service_intact([p for p in ps if p.parameters.get('steam_step') != (6,1)])
    boxes = [(_lo(p),_hi(p)) for p in ps]
    assert service_clear(boxes) and clear(-35,boxes) and avlu_clear(m,boxes)
    for x,y,z in [(-20,1,-23.4),(-24,2,-23.4),(-35,3,-21.5),(-33,1,23.5),
                  (-39,1,26),(-30,.5,21.5)]:
        assert not service_clear([*boxes,[[x,y,z],[x+.2,y+.2,z+.2]]])


def test_imaret():
    from core.architecture.imaret import BAYS, faults, intact
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'imaret':True}))
    doc = m.compose()
    ps = doc.placements
    assert intact(ps)
    for key in ('soup.gate','queue.4','porch.soup.14','soup.37.1','aisle.1.42.2.6'):
        assert not intact([p for p in ps if not (p.parameters.get('keystone')
                           and p.parameters.get('opening_id') == key)])
    for tag in ('hood','kettle','basin_key'):
        p = next(p for p in ps if tag in p.parameters)
        assert not intact([q for q in ps if p is not q])
    boxes = [(_lo(p),_hi(p)) for p in ps]
    assert list(faults(boxes)) == []
    assert avlu_clear(m,boxes)
    for x,y,z in [(20,1,-23.4),(24,1,0),(34.6,1,-18.4),(37,1,-3.4),
                  *((x,12,z) for x,z in BAYS), *((x-1,.4,z) for x,z in BAYS)]:
        assert next(faults([*boxes,[[x,y,z],[x+.2,y+.2,z+.2]]]),None)


def test_pearl():
    from core.architecture.halvet import X, Z, RACES, CELLS, faults, intact
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'pearl':True}))
    ps = m.compose().placements
    assert intact(ps)
    boxes = [(_lo(p),_hi(p)) for p in ps]
    assert list(faults(boxes)) == [] and avlu_clear(m,boxes)
    for u,y,v in [(-23,1,0),(-18,2,0),(0,3,3),(5,3,0),(0,3,5),(0,.3,18),
                  *((u,.4,0) for u in RACES), *((10*i,10,10*j) for i,j in CELLS),
                  *((10*i,3,5*j) for i,j in CELLS if i*j)]:
        x,z = X+u,Z+v
        assert next(faults([*boxes,[[x,y,z],[x+.12,y+.2,z+.12]]]),None)
    for tag in ('pearl_step','pearl','navel','tap'):
        p = next(p for p in ps if tag in p.parameters)
        assert not intact([q for q in ps if p is not q])
    for key in ['pearl.gate','stoking','pearl.z.-15.0','pearl.x.5.1',
                *(f'race.{u}.14' for u in RACES),*(f'feed.{n}' for n in range(28))]:
        p = next(p for p in ps if p.parameters.get('keystone') and p.parameters['opening_id']==key)
        assert not intact([q for q in ps if p is not q])


def test_karavan():
    from core.architecture.karavan import faults, intact, Z, BAYS, SIDES
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'karavan':True}))
    ps = m.compose().placements
    assert intact(ps)
    boxes = [(_lo(p),_hi(p)) for p in ps]
    assert list(faults(boxes)) == [] and avlu_clear(m,boxes)
    for x,y,v in [(20,1,0),(34,3,0),(73.6,3,0),(92,7,0),
                  *((55,4,s*7.3) for s in SIDES), *((61.3,6,s*11) for s in SIDES),
                  *((x,y,s*16) for x in BAYS for s in SIDES for y in (1,6))]:
        z = Z+v
        assert next(faults([*boxes,[[x,y,z],[x+.14,y+.2,z+.14]]]),None)
    for tag in ('toll_sail','han_step','crown_plug','divan','channel'):
        p = next(p for p in ps if tag in p.parameters)
        assert not intact([q for q in ps if p is not q])
    for key in ['han.gate','toll.1','toll.-1',*(f'han.feed.{i}.{s}' for i in range(6) for s in SIDES),
                *(f'han.{s}.{f}.{x}.ring.2' for s in SIDES for f in (0,1) for x in BAYS)]:
        p = next(p for p in ps if p.parameters.get('keystone') and p.parameters['opening_id']==key)
        assert not intact([q for q in ps if p is not q])


def test_kemer():
    from core.architecture.kemer import faults, intact, Z, SIDES
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'kemer':True}))
    ps = m.compose().placements
    assert intact(ps)
    boxes = [(_lo(p),_hi(p)) for p in ps]
    assert list(faults(boxes)) == [] and avlu_clear(m,boxes)
    for x,y,v in [(20,1,0),(92,8,0),*((38+12*i,-8,0) for i in range(10)),
                  *((x,y,s*z) for s in SIDES for x,y,z in [(101,3,6),(68,4,3),(77,8,3),(83,9,1.5)])]:
        y += 14
        z = Z+v
        assert next(faults([*boxes,[[x,y,z],[x+.1,y+.1,z+.1]]]),None)
    for tag in ('rise','bed','curb','seal','mantle','merlon'):
        p = next(p for p in ps if tag in p.parameters)
        assert not intact([q for q in ps if p is not q])
    for key in ['kemer.gate','slot.1','road.-1.1','lantern.3',
                *(f'flood.{i}.0' for i in range(10)),*(f'water.1.{i}.0' for i in range(20))]:
        p = next(p for p in ps if p.parameters.get('keystone') and p.parameters['opening_id']==key)
        assert not intact([q for q in ps if p is not q])


def test_kagit():
    from core.architecture.kagit import faults, intact, Z, SIDES, BAYS
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'kagit':True}))
    ps = m.compose().placements
    assert intact(ps)
    boxes = [(_lo(p),_hi(p)) for p in ps]
    assert not list(faults(boxes)) and avlu_clear(m,boxes)
    for x,y,v in [(20,1,0),(60,6.7,0),*((64+6*i,3,0) for i in range(8)),
                  *((x,y,s*z) for s in SIDES for x,y,z in [(54,4,5.7),(54,6.7,3),
                      (38,4,12.25),(44,7,13),(60,7,18),(50,2,19),(50,1,8)])]:
        z = Z+v
        assert next(faults([*boxes,[[x,y,z],[x+.1,y+.1,z+.1]]]),None)
    for tag in ('leat','lip','branch','dry_step','sheet','beater','collar','paper_key',
                'paper_sail','vat','rim','paper_dome'):
        p = next(p for p in ps if tag in p.parameters)
        assert not intact([q for q in ps if q is not p])
    for key in ['paper.gate','paper.inlet','paper.light.0','fork.1','transfer.-1',
                *(f'leat.{i}.{s}' for i in range(8) for s in SIDES),
                *(f'dryer.{s}.{x}.9' for s in SIDES for x in BAYS)]:
        p = next(p for p in ps if p.parameters.get('keystone') and p.parameters['opening_id']==key)
        assert not intact([q for q in ps if q is not p])


def test_cark():
    from core.architecture.cark import faults, intact, Z, SIDES
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'cark':True}))
    ps = m.compose().placements
    boxes = [(_lo(p),_hi(p)) for p in ps]
    assert intact(ps) and not list(faults(boxes)) and avlu_clear(m,boxes)
    for x,y,v in [(158,20,0),*((x+12*i,y+dy*i,0) for i in range(3)
                              for x,y,dy in [(152,1,0),(113,2,0),(115,7,4.4)]),
                  *((x,y,s*z) for s in SIDES for x,y,z in [(92,1,4),(100,4,4),(108,7,2),
                     (114,10,4),(126,14,4),(138,18,4),(159,21,2)])]:
        z = Z+v
        assert list(faults([[[x,y,z],[x+.1,y+.1,z+.1]]]))
    extension = [p for p in ps if p.position[0]>90]
    assert len(extension)>10000 and intact(extension)
    keys = [p for p in extension if p.parameters.get('keystone') and p.parameters['opening_id'].startswith('cark.')]
    assert len(keys)==198
    for p in keys:
        assert not intact([q for q in extension if p is not q])
    for tag in ('bearing','race','bank','guard','tooth','pour','climb','shaft','rest'):
        p = next(p for p in extension if tag in p.parameters)
        assert not intact([q for q in extension if p is not q])
    for part in ('tyre','bucket','spoke'):
        p = next(p for p in extension if p.parameters.get('rotor',(None,None))[1]==part)
        assert not intact([q for q in extension if p is not q])


def test_tersane():
    import numpy as np
    from core.architecture.tersane import faults, intact, Z, SIDES
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'tersane':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not list(faults(boxes)) and avlu_clear(m,boxes)
    yard = [p for p in ps if p.position[0]>110]
    assert len(yard)>20000 and intact(yard)
    keys = [p for p in yard if p.parameters.get('keystone')]
    assert len(keys)==98
    for p in keys:
        assert not intact([q for q in yard if q is not p])
    for tag in ('way','canvas','oculus','rope_floor','naval_feed','canvas_cap','hawser'):
        p = next(q for q in yard if tag in q.parameters)
        assert not intact([q for q in yard if q is not p])
    for tag in ('apron','rope_step','rope_floor','naval_feed'):
        assert list(faults(boxes[[tag not in p.parameters for p in ps]]))
    for s in SIDES:
        for x,y,v in [(125,1,0),(122,1,6),(117,1,0),(133,1,6),(126,2,15),
                      (133,6,15),(158,7,15),(137,2,7),(171,-2,7)]:
            p = np.array([x,y+4.6,Z+19+s*v])
            assert list(faults(np.vstack((boxes,[[p-.04,p+.04]])))),(s,x,y,v)
        for j in (-3,2):
            rails = [b for p,b in zip(ps,boxes) if 'way' in p.parameters and
                     p.parameters['way'][::2]==(s,j) and p.parameters['way'][3]]
            assert len(rails)==36
            np.testing.assert_allclose(np.array(rails)[:,1,1],4.92-.1*np.arange(36),atol=1e-6)


def test_sirat():
    import numpy as np
    from core.architecture.sirat import faults, intact, Z, SIDES
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'sirat':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not (errors := list(faults(boxes))), errors
    assert avlu_clear(m,boxes)
    bridge = [p for p in ps if p.position[0]>21]
    assert len(bridge)>10000 and intact(bridge)
    keys = [p for p in bridge if p.parameters.get('keystone')]
    assert len(keys)==300
    critical = [p for p in bridge if p.parameters.keys() & {'keystone','toll_shell','incline','guard','water','divan','counter','descent','toll_seal'}]
    assert intact(critical)
    for p in keys:
        assert not intact([q for q in critical if p is not q])
    for tag in ('toll_shell','incline','guard','water','divan','counter','descent','toll_seal'):
        p = next(q for q in critical if tag in q.parameters)
        assert not intact([q for q in critical if p is not q])
    for tag in ('incline','approach','landing','descent','tank_floor','causeway'):
        assert list(faults(boxes[[tag not in p.parameters for p in ps]]))
    for s in SIDES:
        for x,y,v in [(54,1,0),(45,2,3),(31,4,-3),(0,5,0),(6,5,8),(21,5,6),
                      (54,1,9),(45,-2,11),(31,-8,9),(6,-9,0)]:
            p = np.array([78+s*x,14+y,Z+v])
            assert list(faults(np.vstack((boxes,[[p-.04,p+.04]])))),(s,x,y,v)
        for p,b in zip(ps,boxes):
            if 'incline' in p.parameters and p.parameters['incline'][0]==s:
                i = p.parameters['incline'][1]
                np.testing.assert_allclose(b[1,1],14.12+(i+1)/6,atol=1e-6)


def test_rasat():
    import numpy as np
    from core.architecture.rasat import faults, intact, route, Z
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'rasat':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not (errors := list(faults(boxes))), errors[:12]
    assert avlu_clear(m,boxes)
    assert sum(p.position[0]>21 for p in ps)>10000
    critical = [p for p in ps if 'rasat' in p.parameters or p.parameters.get('keystone')]
    assert intact(critical)
    keys = [p for p in critical if p.parameters.get('keystone') and p.parameters['opening_id'].startswith('ras.')]
    assert len(keys)==100
    for p in keys:
        assert not intact([q for q in critical if q is not p])
    for tag in ('shell','index','back','weir','notch','invert','string'):
        p = next(q for q in critical if q.parameters.get('rasat')==tag)
        assert not intact([q for q in critical if q is not p])
    for tag in ('approach','terrace','descent','pit','sight','gauge'):
        assert list(faults(boxes[[p.parameters.get('rasat')!=tag for p in ps]]))
    for x,z,y in list(route())[::21]:
        p = np.array([x,y+1,Z+z])
        assert list(faults(np.vstack((boxes,[[p-.04,p+.04]]))))


def test_ipek():
    import numpy as np
    from core.architecture.ipek import faults, intact, route, Z
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'ipek':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not (errors := list(faults(boxes))), errors[:12]
    assert avlu_clear(m,boxes)
    assert sum(p.position[0]>21 for p in ps)>10000
    critical = [p for p in ps if 'ipek' in p.parameters or p.parameters.get('keystone')]
    assert intact(critical)
    keys = [p for p in critical if p.parameters.get('keystone') and p.parameters['opening_id'].startswith('ipek.')]
    assert len(keys)==80
    for p in keys:
        assert not intact([q for q in critical if q is not p])
    for tag in ('hood','vat','bath','hank','rod','bed','water','rinse','divider','drop','merlon'):
        p = next(q for q in critical if q.parameters.get('ipek')==tag)
        assert not intact([q for q in critical if q is not p])
    for tag in ('court','flight','loft','step','walk'):
        assert list(faults(boxes[[p.parameters.get('ipek')!=tag for p in ps]]))
    for x,z,y in list(route())[::21]:
        p = np.array([x,y+1,Z+z])
        assert list(faults(np.vstack((boxes,[[p-.04,p+.04]]))))


def test_karhane():
    import numpy as np
    from core.architecture.karhane import faults, intact, route, Z
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'karhane':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not (errors := list(faults(boxes))), errors[:12]
    assert avlu_clear(m,boxes)
    assert sum(p.position[0]>21 for p in ps)>10000
    critical = [p for p in ps if 'karhane' in p.parameters or p.parameters.get('keystone')]
    assert intact(critical)
    keys = [p for p in critical if p.parameters.get('keystone') and p.parameters['opening_id'].startswith('karhane.')]
    assert len(keys)==138
    for p in keys:
        assert not intact([q for q in critical if q is not p])
    for tag in ('block','cap','liner','chute','runner','pool','floe','feed','spill','bed','water','outlet','tower'):
        p = next(q for q in critical if q.parameters.get('karhane')==tag)
        assert not intact([q for q in critical if q is not p])
    for tag in ('court','bridge','apron','stair','rise'):
        assert list(faults(boxes[[p.parameters.get('karhane')!=tag for p in ps]]))
    for x,z,y in list(route())[::21]:
        p = np.array([x,y+13.5,Z+z])
        assert list(faults(np.vstack((boxes,[[p-.04,p+.04]]))))


def test_fener():
    import numpy as np
    from core.architecture.fener import faults, intact, route, Z
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'fener':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not (errors := list(faults(boxes))), errors[:12]
    assert avlu_clear(m,boxes)
    assert sum(p.position[0]>21 for p in ps)>10000
    critical = [p for p in ps if 'fener' in p.parameters or p.parameters.get('keystone')]
    assert intact(critical)
    keys = [p for p in critical if p.parameters.get('keystone') and p.parameters['opening_id'].startswith('fener.')]
    assert len(keys)==163
    for p in keys:
        assert not intact([q for q in critical if q is not p])
    for tag in ('step','blade','spindle','table','deck','shell','hood','fort','fire','jet','drop','tail','bed','desk'):
        parts = [q for q in critical if q.parameters.get('fener')==tag]
        for p in parts if 'link' in parts[0].parameters else parts[:1]:
            assert not intact([q for q in critical if q is not p])
    for tag in ('quay','sill'):
        assert list(faults(boxes[[p.parameters.get('fener')!=tag for p in ps]]))
    for x,z,y in list(route())[::5]:
        p = np.array([x,y+1,Z+z])
        assert list(faults(np.vstack((boxes,[[p-.04,p+.04]]))))


def test_boyahane():
    import numpy as np
    from core.architecture.boyahane import faults, intact, route, Z
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'boyahane':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not (errors := list(faults(boxes))), errors[:12]
    assert avlu_clear(m,boxes)
    assert sum(p.position[0]>21 for p in ps)>10000
    critical = [p for p in ps if 'boyahane' in p.parameters or p.parameters.get('keystone')]
    assert intact(critical)
    keys = [p for p in critical if p.parameters.get('keystone') and p.parameters['opening_id'].startswith('boyahane.')]
    assert len(keys)==116
    for p in keys:
        assert not intact([q for q in critical if q is not p])
    for tag,n in dict(chain=792,bar=72,silk=3456,rim=384,liquor=216,merlon=96).items():
        parts = [p for p in critical if p.parameters.get('boyahane')==tag]
        assert len(parts)==n
        assert not intact([q if q is not parts[-1] else parts[0] for q in critical])
    for tag in {p.parameters['boyahane'] for p in critical if 'boyahane' in p.parameters}:
        p = next(q for q in critical if q.parameters.get('boyahane')==tag)
        assert not intact([q for q in critical if q is not p])
    for tag in ('apron','floor','rise','bed','fort'):
        assert list(faults(boxes[[p.parameters.get('boyahane')!=tag for p in ps]]))
    for x,z,y in list(route())[::19]:
        p = np.array([x,y+1,Z+z])
        assert list(faults(np.vstack((boxes,[[p-.04,p+.04]]))))


def test_tuzla():
    import numpy as np
    from core.architecture.tuzla import faults, intact, route, Z
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'tuzla':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not (errors := list(faults(boxes))), errors[:12]
    assert avlu_clear(m,boxes)
    assert sum(p.position[0]>21 for p in ps)>10000
    critical = [p for p in ps if 'tuzla' in p.parameters or p.parameters.get('keystone')]
    assert intact(critical)
    keys = [p for p in critical if p.parameters.get('keystone') and p.parameters['opening_id'].startswith('tuzla.')]
    assert len(keys)==60
    for p in keys:
        assert not intact([q for q in critical if q is not p])
    for tag,n in dict(chain=80,gate=64,brine=672,salt=192,merlon=96,beam=20).items():
        parts = [p for p in critical if p.parameters.get('tuzla')==tag]
        assert len(parts)==n
        assert not intact([q if q is not parts[-1] else parts[0] for q in critical])
    for tag in {p.parameters['tuzla'] for p in critical if 'tuzla' in p.parameters}:
        p = next(q for q in critical if q.parameters.get('tuzla')==tag)
        assert not intact([q for q in critical if q is not p])
    for tag in ('entry','floor','rise','bed','pier','quay'):
        assert list(faults(boxes[[p.parameters.get('tuzla')!=tag for p in ps]]))
    for x,z,y in list(route())[::19]:
        p = np.array([x,y+1,Z+z])
        assert list(faults(np.vstack((boxes,[[p-.04,p+.04]]))))


def test_buzluk():
    import numpy as np
    from core.architecture.buzluk import faults, intact, route, Z
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'buzluk':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not (errors := list(faults(boxes))), errors[:12]
    assert avlu_clear(m,boxes)
    assert sum(p.position[0]>21 for p in ps)>10000
    critical = [p for p in ps if 'buzluk' in p.parameters or p.parameters.get('keystone')]
    assert intact(critical)
    keys = [p for p in critical if p.parameters.get('keystone') and p.parameters['opening_id'].startswith('buzluk.')]
    assert len(keys)==120
    for p in keys:
        assert not intact([q for q in critical if q is not p])
    for tag,n in dict(liner=720,felt=720,jacket=720,step=288,merlon=64,load=2).items():
        parts = [p for p in critical if p.parameters.get('buzluk')==tag]
        assert len(parts)==n
        assert not intact([q if q is not parts[-1] else parts[0] for q in critical])
    for tag in {p.parameters['buzluk'] for p in critical if 'buzluk' in p.parameters}:
        p = next(q for q in critical if q.parameters.get('buzluk')==tag)
        assert not intact([q for q in critical if q is not p])
    for tag in ('entry','step','deck','walk','court'):
        assert next(faults(boxes[[p.parameters.get('buzluk')!=tag for p in ps]]))
    for x,z,y in list(route())[::10]:
        p = np.array([x,y+1,Z+z])
        assert next(faults(np.vstack((boxes,[[p-.04,p+.04]]))))


def test_koza():
    import numpy as np
    from core.architecture.koza import faults, intact, route, Z
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'koza':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not (errors := list(faults(boxes))), errors[:12]
    assert avlu_clear(m,boxes)
    assert sum(p.position[0]>21 for p in ps)>10000
    critical = [p for p in ps if 'koza' in p.parameters or p.parameters.get('keystone')]
    assert intact(critical)
    beams = [p for p in critical if p.parameters.get("koza")=="balance"]
    for p in critical:
        if p.parameters.get("koza")=="chain" and np.isclose(_hi(p)[1],5.62):
            assert any(np.all(_lo(b)[::2]<=_lo(p)[::2]) and np.all(_hi(b)[::2]>=_hi(p)[::2])
                       and np.isclose(_lo(b)[1],_hi(p)[1]) for b in beams)
    keys = [p for p in critical if p.parameters.get('keystone') and p.parameters['opening_id'].startswith('koza.')]
    assert len(keys)==174
    for p in keys:
        assert not intact([q for q in critical if q is not p])
    for tag,n in dict(incline=576,bolt=254,pan=8,merlon=48,dais=108,balance=2).items():
        parts = [p for p in critical if p.parameters.get('koza')==tag]
        assert len(parts)==n
        assert not intact([q if q is not parts[-1] else parts[0] for q in critical])
    for tag in {p.parameters['koza'] for p in critical if 'koza' in p.parameters}:
        p = next(q for q in critical if q.parameters.get('koza')==tag)
        assert not intact([q for q in critical if q is not p])
    for tag in ('entry','incline','bridge','yard','floor'):
        assert next(faults(boxes[[p.parameters.get('koza')!=tag for p in ps]]))
    for x,z,y in list(route())[::10]:
        p = np.array([x,y+1,Z+z])
        assert next(faults(np.vstack((boxes,[[p-.04,p+.04]]))))


def test_memlaha():
    import numpy as np
    from core.architecture.memlaha import faults, intact, route, Z
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'memlaha':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not (errors := list(faults(boxes))), errors[:12]
    assert avlu_clear(m,boxes)
    assert sum(p.position[0]>21 for p in ps)>10000
    critical = [p for p in ps if 'memlaha' in p.parameters or p.parameters.get('keystone')]
    assert intact(critical)
    keys = [p for p in critical if p.parameters.get('keystone') and
            p.parameters['opening_id'].startswith(('memlaha.', 'tuzla.'))]
    assert len(keys)==116
    for p in keys:
        assert not intact([q for q in critical if q is not p])
    for tag in {p.parameters['memlaha'] for p in critical if 'memlaha' in p.parameters}:
        p = next(q for q in critical if q.parameters.get('memlaha')==tag)
        assert not intact([q for q in critical if q is not p])
    for tag in ('entry','grade','floor','jetty','lip'):
        assert next(faults(boxes[[p.parameters.get('memlaha')!=tag for p in ps]]))
    for x,z,y in list(route())[::6]:
        p = np.array([x,y+1,Z+z])
        assert next(faults(np.vstack((boxes,[[p-.04,p+.04]]))))


def test_havuz():
    import numpy as np
    from core.architecture.havuz import faults, intact, route, Z
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'havuz':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not (errors := list(faults(boxes))), errors[:12]
    assert avlu_clear(m,boxes)
    assert sum(p.position[0]>21 for p in ps)>10000
    critical = [p for p in ps if 'havuz' in p.parameters or p.parameters.get('keystone')]
    assert intact(critical)
    keys = [p for p in critical if p.parameters.get('keystone') and
            p.parameters['opening_id'].startswith('havuz.')]
    assert len(keys)==92
    for p in keys:
        assert not intact([q for q in critical if q is not p])
    for tag in {p.parameters['havuz'] for p in critical if 'havuz' in p.parameters}:
        p = next(q for q in critical if q.parameters.get('havuz')==tag)
        assert not intact([q for q in critical if q is not p])
    for tag in ('entry','step','floor','apron','bed'):
        assert next(faults(boxes[[p.parameters.get('havuz')!=tag for p in ps]]))
    for x,z,y,w in route():
        p = np.array([x,y+5.58,Z+z])
        assert next(faults(np.vstack((boxes,[[p-.04,p+.04]]))))


def test_kantar():
    import numpy as np
    from core.architecture.kantar import faults, intact, route, Z
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'kantar':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not (errors := list(faults(boxes))), errors[:12]
    assert avlu_clear(m,boxes)
    assert sum(p.position[0]>21 for p in ps)>10000
    critical = [p for p in ps if 'kantar' in p.parameters or p.parameters.get('keystone')]
    assert intact(critical)
    keys = [p for p in critical if p.parameters.get('keystone') and
            p.parameters['opening_id'].startswith('kantar.')]
    assert len(keys)==110
    for p in keys:
        assert not intact([q for q in critical if q is not p])
    for tag in {p.parameters['kantar'] for p in critical if 'kantar' in p.parameters}:
        p = next(q for q in critical if q.parameters.get('kantar')==tag)
        assert not intact([q for q in critical if q is not p])
    for tag in ('entry','rise','floor','court','road','gate'):
        assert next(faults(boxes[[p.parameters.get('kantar')!=tag for p in ps]]))
    for x,z,y,w in route():
        p = np.array([x,y+5.58,Z+z])
        assert next(faults(np.vstack((boxes,[[p-.04,p+.04]]))))


def test_maslak_damage():
    import numpy as np
    from core.architecture.maslak import faults, intact, route, Z
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'maslak':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not (errors := list(faults(boxes))), errors[:12]
    assert avlu_clear(m,boxes)
    assert sum(p.position[0]>21 for p in ps)>10000
    critical = [p for p in ps if p.parameters.get('maslak')=='pipe' or
                (p.parameters.get('keystone') and p.parameters['opening_id'].startswith(('kantar.','maslak.')))]
    assert intact(critical)
    for p in critical:
        assert not intact([q for q in critical if q is not p])
        if 'joint' in p.parameters:
            x,y,z = p.position
            p.position = x,y+.15,z
            assert not intact(critical)
            p.position = x,y,z
    for tag in ('rise','deck','walk','fall'):
        assert next(faults(boxes[[p.parameters.get('maslak')!=tag for p in ps]]))
    for x,z,y,w in list(route())[::5]:
        p = np.array([x,y+5.58,Z+z])
        assert next(faults(np.vstack((boxes,[[p-.04,p+.04]]))))


def test_zincir_sea_gate_damage():
    import numpy as np
    from core.architecture.zincir import faults, intact, route, Z
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'zincir':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not list(faults(boxes)) and avlu_clear(m,boxes)
    assert sum(p.position[0]>21 for p in ps)>10000
    critical = [p for p in ps if (t:=p.parameters).get('zincir') in
                ('fire','stock','weight','pivot','hanger','anvil') or
                any(k in t for k in ('arm','flume','link')) or
                (t.get('keystone') and t['opening_id'].startswith('zincir.'))]
    assert len(critical)==529 and intact(critical)
    for p in critical:
        assert not intact([q for q in critical if q is not p])
        if any(k in p.parameters for k in ('link','arm','flume')):
            x,y,z = p.position
            p.position = x,y+.2,z
            assert not intact(critical)
            p.position = x,y,z
    for tag in ('bed','passage','step','quay'):
        assert next(faults(boxes[[p.parameters.get('zincir')!=tag for p in ps]]))
    for x,z,y,w in list(route())[::4]:
        p = np.array([x,y+5.58,Z+z])
        assert next(faults(np.vstack((boxes,[[p-.04,p+.04]]))))


def test_darphane_drive_and_stair_damage():
    import numpy as np
    from core.architecture.darphane import critical, faults, intact, route, Z
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'darphane':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not list(faults(boxes)) and avlu_clear(m,boxes)
    assert sum(p.position[0]>21 for p in ps)>10000
    parts = [p for p in ps if critical(p)]
    assert len(parts)==642 and intact(parts)
    for p in parts:
        assert not intact([q for q in parts if q is not p])
        if p.parameters.get('drive',(None,None))[1]=='race':
            x,y,z = p.position
            p.position = x,y+.2,z
            assert not intact(parts)
            p.position = x,y,z
    tags = np.array([p.parameters.get('mint',None) for p in ps],dtype=object)
    for i in range(60):
        assert next(faults(boxes[tags!=i]))
    for x,z,y,w in route():
        p = np.array([x,y+5.58,Z+z])
        assert next(faults(np.vstack((boxes,[[p-.04,p+.04]]))))


def test_deve_caravan_and_water_damage():
    import numpy as np
    from core.architecture.deve import critical, faults, intact, route, Z
    m = Mosque(BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                            width=42, height=60, depth=72, bays=20, parameters={'deve':True}))
    ps = m.compose().placements
    boxes = np.array([(_lo(p),_hi(p)) for p in ps])
    assert not (errors := list(faults(boxes))), errors[:8]
    assert avlu_clear(m,boxes) and sum(p.position[0]>21 for p in ps)>10000
    parts = [p for p in ps if critical(p)]
    assert len(parts)==764 and intact(parts)
    for p in parts:
        assert not intact([q for q in parts if q is not p])
        if 'water' in p.parameters:
            x,y,z = p.position
            p.position = x,y+.2,z
            assert not intact(parts)
            p.position = x,y,z
    for x,z,w in route():
        p = np.array([x,5.7,Z+z])
        assert next(faults(np.vstack((boxes,[[p-.04,p+.04]])), [(x,z,w)]))
    for bed in ((38,5),(81,28),(81,9),(81,46)):
        assert next(faults(boxes[[p.parameters.get('bed')!=bed for p in ps]]))
