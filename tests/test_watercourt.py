"""Damage the Court of Four Streams."""
from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque, FORMS, rule_checks, _lo, _hi
from core.architecture.watercourt import faults


def test_watercourt():
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'watercourt': True})
    result = build(request)
    assert result.quality.status == 'pass'
    doc = result.document
    assert len(doc.placements) > 10000
    doc.metadata.clear()
    for tag in ('stream.gate','kiosk.1.x.-1.0','kiosk.-1.z.1.3','muqarnas','bridge','rill','pool',
                *(f'diwan.{i}' for i in range(20))):
        i = next(i for i,p in enumerate(doc.placements) if p.parameters.get('part') == tag or
                 (p.parameters.get('opening_id') == tag and p.parameters.get('keystone')))
        member = doc.placements.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code == 'watercourt' and not ok, tag
        doc.placements.insert(i, member)
    m = Mosque(request)
    m.plan()
    boxes = [(_lo(p),_hi(p)) for p in doc.placements]
    for x,y,v in [(0,1,-19), (-13,1,1), (8,1,-3), (-3.5,1,0), (0,1,14),
                  (0,.03,6), (-8,.03,0), (0,.03,0)]:
        z = v-m.d/2-18
        block = ((x-.2,y,z-.2),(x+.2,y+.5,z+.2))
        assert any(faults(m, boxes+[block]))


def test_albolafia():
    from core.architecture.albolafia import RISE, faults, intact
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'noria': True})
    result = build(request)
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status=='fail']
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    assert len(members)>10000 and intact(members)
    keys = [p for p in members if p.parameters.get('keystone') and
            str(p.parameters.get('opening_id')).startswith(('acequia.', 'river.', 'carrier.'))]
    assert len(keys)==123
    for p in keys:
        assert not intact([q for q in members if q is not p])
    for tag in ('spoke','scoop','rim','cheek','paddle','axle','ascent','acequia'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag)
        member = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='noria' and not ok, tag
        members.insert(i,member)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes))
    for x,y,v in [(15,1,0),(18,1,-2),(22,2,-4),(28,5.4,-4),(30,6,-2),
                  (36,1,0),(36,6,0),(20,5.7,1.5),(47,5.7,1.5)]:
        z = v-m.d/2-18
        y += RISE
        assert any(faults(m,boxes+[((x-.1,y,z-.1),(x+.1,y+.5,z+.1))]))


def test_dyeworks():
    from core.architecture.dyeworks import RISE, X, cascade, faults, intact
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'dyeworks': True})
    result = build(request)
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status=='fail']
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    assert len(members)>10000 and intact(members)
    keys = [p for p in members if p.parameters.get('keystone') and
            str(p.parameters.get('opening_id')).startswith('indigo.')]
    assert len(keys)==181
    for key in keys:
        assert not intact([p for p in members if p is not key])
    for tag in ('settler','fall','inlet_tile','quay_paving'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 (tag!='quay_paving' or 45<_hi(p)[0]<46.5 and _hi(p)[2]>-30 and _lo(p)[2]<3))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='dyeworks' and not ok, tag
        members.insert(i,p)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes))
    route = [(33.75,1,3),(X,1,6),(41,1,28),(45.5,1,17),(50.5,1,40)]
    for x,y,v in route+[(X,y+.05,(a+b)/2) for a,b,y,r in cascade()]:
        z = v-m.d/2-18
        y += m.y_f
        assert any(faults(m,boxes+[((x-.1,y,z-.1),(x+.1,y+.1,z+.1))]))


def test_mirage():
    from core.architecture.mirage import RISE, X, C, falls, faults, intact, origin
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'mirage': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status=='fail']
    assert len(members)>10000 and intact(members)
    keys = [p for p in members if p.parameters.get('keystone') and
            str(p.parameters.get('opening_id')).startswith('mirage.')]
    assert len(keys)==97
    for key in keys:
        assert not intact([p for p in members if p is not key])
    for tag in ('shell_tile','pendant','mirror','garden_step','chadar','lily','outlet'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 (tag!='garden_step' or _hi(p)[0]>X-3 and _lo(p)[0]<X-2) and
                 (tag!='chadar' or abs(_hi(p)[1]-m.y_f-next(falls())[1])<1e-5))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='mirage' and not ok, tag
        members.insert(i,p)
    route = [(C,1,20),(C,1,70),(C+7.5,1,45),(X-2.5,6,30),(X+2,1,36),
             (X+1,5.6,25),(X-1,5.6,38),(C,-.08,45),(X+2,5.6,45.5)]
    for x,y,v in route+[(x+.2,y+.04,45.5) for x,y in falls()]:
        z = origin(m)+v
        y += m.y_f
        assert any(faults(m,boxes+[((x-.1,y,z-.1),(x+.1,y+.1,z+.1))]))


def test_azud():
    from core.architecture.azud import RISE, X, COURTS, faults, intact, origin
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'azud': True})
    result = build(request)
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status=='fail']
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert len(members)>10000 and intact(members) and not list(faults(m,boxes))
    keys = [p for p in members if p.parameters.get('keystone') and
            str(p.parameters.get('opening_id')).startswith('azud.')]
    assert len(keys)==193
    for key in keys:
        assert not intact([p for p in keys if p is not key])
    for tag in ('decant','flush','azud_fall','azud_step','bench'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 (tag!='bench' or abs(_hi(p)[2]-origin(m)-14)<1.7) and
                 (tag!='azud_step' or abs(_hi(p)[1]-m.y_f-.18)<1e-5))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='azud' and not ok, tag
        members.insert(i,p)
    for v,h in COURTS:
        for u,d,y in [(0,0,.08),(12,0,.08),(12,-1.25,1),(12,1.25,1),(-7,0,1)]:
            x,z,f = X+u,origin(m)+v+d,m.y_f+h+y
            assert any(faults(m,boxes+[((x-.1,f,z-.1),(x+.1,f+.1,z+.1))]))


def test_harir():
    from core.architecture.harir import RISE, X, HALLS, faults, intact, origin
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'harir': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert len(members)>10000 and intact(members)
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status=='fail']
    critical = [p for p in members if 'house' in p.parameters or
                (p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('harir.'))]
    assert len(critical)==3778 and intact(critical)
    for i,p in enumerate(critical):
        if 'house' not in p.parameters or p.parameters['station']==0:
            assert not intact(critical[:i]+critical[i+1:])
    for tag in ('settler','fall','silk_step','sun_deck','steam_shell','copper'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 (tag!='silk_step' or abs(_hi(p)[1]-m.y_f-.18)<1e-5) and
                 (tag!='sun_deck' or _lo(p)[0]<X+22<_hi(p)[0]+1e-6))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='harir' and not ok, tag
        members.insert(i,p)
    lanes = [(u,1,v) for v in HALLS for u in (7,8.4,13.6,15)]
    lanes += [(u,y,v) for u in (22,26) for y,v in [(1,30),(6,30),(3,10)]]
    for u,y,v in lanes:
        x,z,f = X+u,origin(m)+v,m.y_f+y
        assert any(faults(m,boxes+[((x-.1,f,z-.1),(x+.1,f+.1,z+.1))]))


def test_aljibe():
    from core.architecture.aljibe import RISE, X, faults, intact, origin, lanes
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'aljibe': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert result.quality.status == 'pass'
    keys = [p for p in members if p.parameters.get('keystone') and
            str(p.parameters.get('opening_id')).startswith('aljibe.')]
    assert len(members)>10000 and len(keys)==75 and intact(keys)
    for key in keys:
        assert not intact([p for p in keys if p is not key])
    for tag in ('filter','spill','conduit','tank','descent','landing'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 any(a<X+r and b>X+l and c<origin(m)+end and d>origin(m)+start and
                     abs(_hi(p)[1]-m.y_f-y)<1e-5 for (a,_,c),(b,_,d) in [boxes[i]]
                     for l,r,y,start,end,_ in lanes()))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='aljibe' and not ok, tag
        members.insert(i,p)
    for l,r,y,start,end,h in lanes():
        x,z,f = X+(l+r)/2,origin(m)+(start+end)/2,m.y_f+y+h/2
        assert any(faults(m,boxes+[((x-.05,f,z-.05),(x+.05,f+.05,z+.05))]))


def test_waraq():
    from core.architecture.waraq import RISE, X, faults, intact, origin, lanes
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'waraq': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert result.quality.status == 'pass' and len(members)>10000
    load = [p for p in members if 'mill_index' in p.parameters or
            (p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('waraq.'))]
    assert intact(load)
    keys = [p for p in load if p.parameters.get('keystone')]
    assert len(keys)==65
    for key in keys+[next(p for p in load if p.parameters.get('part')==tag) for tag in
                     ('float','arm','felloe','spindle','cam','pestle','tappet','shoe','oculus_shell')]:
        assert not intact([p for p in load if p is not key])
    for tag in ('entry_mat','mill_floor','inlet_tile','rag_pool','spill'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 any(a<X+r-.001 and b>X+l+.001 and c<origin(m)+end-.001 and d>origin(m)+start+.001 and
                     abs(_hi(p)[1]-m.y_f-y)<1e-5 for (a,_,c),(b,_,d) in [boxes[i]]
                     for l,r,y,start,end,_ in lanes()))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='waraq' and not ok, tag
        members.insert(i,p)
    for l,r,y,start,end,h in lanes():
        x,z,f = X+(l+r)/2,origin(m)+(start+end)/2,m.y_f+y+h/2
        assert any(faults(m,boxes+[((x-.05,f,z-.05),(x+.05,f+.05,z+.05))]))


def test_sikka():
    from core.architecture.sikka import RISE, X, faults, intact, origin, lanes
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'sikka': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert result.quality.status == 'pass' and len(members)>10000
    load = [p for p in members if 'mint_index' in p.parameters or
            (p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('sikka.'))]
    assert intact(load)
    keys = [p for p in load if p.parameters.get('keystone')]
    assert len(keys)==183
    for key in keys+[next(p for p in load if p.parameters.get('part')==tag) for tag in
                     ('bucket','rim','spoke','camshaft','lobe','helve','die','cornice','cupola')]:
        assert not intact([p for p in load if p is not key])
    for tag in ('threshold','court','inlet_tile','chute','tread','treasury'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 any(a<X+r-.001 and b>X+l+.001 and c<origin(m)+end-.001 and d>origin(m)+start+.001 and
                     abs(_hi(p)[1]-m.y_f-y)<1e-5 for (a,_,c),(b,_,d) in [boxes[i]]
                     for l,r,y,start,end,_ in lanes()))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='sikka' and not ok, tag
        members.insert(i,p)
    for l,r,y,start,end,h in lanes():
        x,z,f = X+(l+r)/2,origin(m)+(start+end)/2,m.y_f+y+h/2
        assert any(faults(m,boxes+[((x-.05,f,z-.05),(x+.05,f+.05,z+.05))]))


def test_rukham():
    from core.architecture.rukham import RISE, X, faults, intact, origin, lanes
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'rukham': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert result.quality.status == 'pass' and len(members)>10000
    load = [p for p in members if 'saw_id' in p.parameters or
            (p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('rukham.'))]
    assert intact(load)
    keys = [p for p in load if p.parameters.get('keystone')]
    assert len(keys)==57
    for key in keys+[next(p for p in load if p.parameters.get('part')==tag) for tag in
                     ('float','felloe','spoke','saw_axle','crank','pitman','blade','bond','shell')]:
        assert not intact([p for p in load if p is not key])
    for tag in ('threshold','forecourt','inlet_tile','race','rise','exchange','terrace'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 any(a<X+r-.001 and b>X+l+.001 and c<origin(m)+end-.001 and d>origin(m)+start+.001 and
                     abs(_hi(p)[1]-m.y_f-y)<1e-5 for (a,_,c),(b,_,d) in [boxes[i]]
                     for l,r,y,start,end,h in lanes() if tag!="terrace" or h>2))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='rukham' and not ok, tag
        members.insert(i,p)
    for l,r,y,start,end,h in lanes():
        x,z,f = X+(l+r)/2,origin(m)+(start+end)/2,m.y_f+y+h/2
        assert any(faults(m,boxes+[((x-.05,f,z-.05),(x+.05,f+.05,z+.05))]))


def test_rasad():
    from core.architecture.rasad import RISE, X, faults, intact, origin, lanes
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'rasad': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert result.quality.status == 'pass' and len(members)>10000, [str(c)[:400] for c in result.quality.checks if c.status == "fail"]
    load = [p for p in members if 'sky_id' in p.parameters or
            (p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('rasad.'))]
    assert intact(load)
    keys = [p for p in load if p.parameters.get('keystone')]
    assert len(keys)==41
    for key in keys+[next(p for p in load if p.parameters.get('part')==tag) for tag in
                     ('shaft','vane','spoke','rim','sphere','boss','ecliptic','cap','tie','arm','scale')]:
        assert not intact([p for p in load if p is not key])
    for tag in ('threshold','approach','inlet_tile','flume','stylobate'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 any(a<X+r-.001 and b>X+l+.001 and c<origin(m)+end-.001 and d>origin(m)+start+.001 and
                     abs(_hi(p)[1]-m.y_f-y)<1e-5 for (a,_,c),(b,_,d) in [boxes[i]]
                     for l,r,y,start,end,h in lanes()))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='rasad' and not ok, tag
        members.insert(i,p)
    for l,r,y,start,end,h in lanes():
        x,z,f = X+(l+r)/2,origin(m)+(start+end)/2,m.y_f+y+h/2
        assert any(faults(m,boxes+[((x-.05,f,z-.05),(x+.05,f+.05,z+.05))]))


def test_xativa():
    from core.architecture.xativa import RISE, X, faults, intact, origin, lanes
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'xativa': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert result.quality.status == 'pass' and len(members)>10000, [str(c)[:400] for c in result.quality.checks if c.status == 'fail']
    load = [p for p in members if 'dryer' in p.parameters or
            (p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('xativa.'))]
    assert intact(load)
    keys = [p for p in load if p.parameters.get('keystone')]
    assert len(keys)==68
    for key in keys+[next(p for p in load if p.parameters.get('part')==tag) for tag in ('belt','folio','lattice')]:
        assert not intact([p for p in load if p is not key])
    for tag in ('causeway','parvis','mill_floor','inlet_tile'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 any(a<X+r-.001 and b>X+l+.001 and c<origin(m)+end-.001 and d>origin(m)+start+.001 and
                     abs(_hi(p)[1]-m.y_f-y)<1e-5 for (a,_,c),(b,_,d) in [boxes[i]]
                     for l,r,y,start,end,h in lanes()))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='xativa' and not ok, tag
        members.insert(i,p)
    for l,r,y,start,end,h in lanes():
        x,z,f = X+(l+r)/2,origin(m)+(start+end)/2,m.y_f+y+h/2
        assert any(faults(m,boxes+[((x-.05,f,z-.05),(x+.05,f+.05,z+.05))]))


def test_maydan():
    from core.architecture.maydan import RISE, X, faults, intact, origin, lanes
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'maydan': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert result.quality.status == 'pass' and len(members)>10000, [str(c)[:400] for c in result.quality.checks if c.status == 'fail']
    load = [p for p in members if 'arena' in p.parameters or
            (p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('maydan.'))]
    assert intact(load)
    keys = [p for p in load if p.parameters.get('keystone')]
    assert len(keys)==215
    for key in keys+[next(p for p in load if p.parameters.get('part')==tag) for tag in ('bench','haunch','rise','pool','melon','patrol')]:
        assert not intact([p for p in load if p is not key])
    for tag in ('forecourt','parade','scala','tribune','sluice','inlet_tile','landing'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 any(a<X+r-.001 and b>X+l+.001 and c<origin(m)+end-.001 and d>origin(m)+start+.001 and
                     abs(_hi(p)[1]-m.y_f-y)<1e-5 for (a,_,c),(b,_,d) in [boxes[i]]
                     for l,r,y,start,end,h in lanes()))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='maydan' and not ok, tag
        members.insert(i,p)
    # Exercise every clearance envelope in a single sweep.
    blocked = boxes.copy()
    for l,r,y,start,end,h in lanes():
        x,z,f = X+(l+r)/2,origin(m)+(start+end)/2,m.y_f+y+h/2
        blocked.append(((x-.05,f,z-.05),(x+.05,f+.05,z+.05)))
    assert len(list(faults(m,blocked))) == len(list(lanes())) == 66


def test_zayt():
    from core.architecture.zayt import RISE, X, faults, intact, origin, lanes
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'zayt': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert result.quality.status == 'pass' and len(members)>10000, [str(c)[:400] for c in result.quality.checks if c.status == 'fail']
    load = [p for p in members if 'oil' in p.parameters or
            (p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('zayt.'))]
    assert intact(load)
    keys = [p for p in load if p.parameters.get('keystone')]
    assert len(keys)==172
    for key in keys+[next(p for p in load if p.parameters.get('part')==tag) for tag in ('cupola','crown','drum','bed','rim','runner','amphora')]:
        assert not intact([p for p in load if p is not key])
    for tag in ('oil_quay','ferry','settler','fall','inlet_tile'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 any(a<X+r-.001 and b>X+l+.001 and c<origin(m)+end-.001 and d>origin(m)+start+.001 and
                     abs(_hi(p)[1]-m.y_f-y)<1e-5 for (a,_,c),(b,_,d) in [boxes[i]]
                     for l,r,y,start,end,h in lanes()))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='zayt' and not ok, tag
        members.insert(i,p)
    # Exercise every clearance envelope in a single sweep.
    blocked = boxes.copy()
    for l,r,y,start,end,h in lanes():
        x,z,f = X+(l+r)/2,origin(m)+(start+end)/2,m.y_f+y+h/2
        blocked.append(((x-.05,f,z-.05),(x+.05,f+.05,z+.05)))
    assert len(list(faults(m,blocked))) == len(list(lanes())) == 51


def test_kitab():
    from core.architecture.kitab import RISE, X, faults, intact, origin, lanes
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'kitab': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert result.quality.status == 'pass' and len(members)>10000, [str(c)[:400] for c in result.quality.checks if c.status == 'fail']
    load = [p for p in members if 'book' in p.parameters or p.parameters.get('part') in ('binding','leaf') or
            (p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('kitab.'))]
    assert intact(load)
    keys = [p for p in load if p.parameters.get('keystone')]
    assert len(keys)==178
    for key in keys+[next(p for p in load if p.parameters.get('part')==tag) for tag in ('sky','oculus','belt','bench','binding','leaf')]:
        assert not intact([p for p in load if p is not key])
    for tag in ('forum','book_bridge','rag_pool','spill','inlet_tile'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 any(a<X+r-.001 and b>X+l+.001 and c<origin(m)+end-.001 and d>origin(m)+start+.001 and
                     abs(_hi(p)[1]-m.y_f-y)<1e-5 for (a,_,c),(b,_,d) in [boxes[i]]
                     for l,r,y,start,end,h in lanes()))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='kitab' and not ok, tag
        members.insert(i,p)
    # Exercise every clearance envelope in a single sweep.
    blocked = boxes.copy()
    for l,r,y,start,end,h in lanes():
        x,z,f = X+(l+r)/2,origin(m)+(start+end)/2,m.y_f+y+h/2
        blocked.append(((x-.05,f,z-.05),(x+.05,f+.05,z+.05)))
    assert len(list(faults(m,blocked))) == len(list(lanes()))


def test_attar():
    from core.architecture.attar import RISE, X, faults, intact, origin, lanes
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'attar': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert result.quality.status == 'pass' and len(members)>10000, [str(c)[:400] for c in result.quality.checks if c.status == 'fail']
    load = [p for p in members if 'attar' in p.parameters or p.parameters.get('part') in ('lock_leaf','swan_neck','condenser') or
            (p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('attar.'))]
    assert intact(load)
    keys = [p for p in load if p.parameters.get('keystone')]
    assert len(keys)==157
    for key in keys+[next(p for p in load if p.parameters.get('part')==tag) for tag in ('shell','eye','belt','receiver','retort','lock_leaf','swan_neck','condenser')]:
        assert not intact([p for p in load if p is not key])
    for tag in ('court','bridge','rill','terrace','tread','inlet_tile','water'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 any(a<X+r-.001 and b>X+l+.001 and c<origin(m)+end-.001 and d>origin(m)+start+.001 and
                     abs(_hi(p)[1]-m.y_f-y)<1e-5 for (a,_,c),(b,_,d) in [boxes[i]]
                     for l,r,y,start,end,h in lanes()))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='attar' and not ok, tag
        members.insert(i,p)
    # Exercise every clearance envelope in a single sweep.
    blocked = boxes.copy()
    for l,r,y,start,end,h in lanes():
        x,z,f = X+(l+r)/2,origin(m)+(start+end)/2,m.y_f+y+h/2
        blocked.append(((x-.05,f,z-.05),(x+.05,f+.05,z+.05)))
    assert len(list(faults(m,blocked))) == len(list(lanes()))


def test_mizan():
    from core.architecture.mizan import RISE, X, faults, intact, origin, lanes
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'mizan': 4})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert result.quality.status == 'pass' and len(members)>10000, [str(c)[:400] for c in result.quality.checks if c.status == 'fail']
    load = [p for p in members if 'mizan' in p.parameters or p.parameters.get('part') in ('float','fork','pivot','gnomon') or
            (p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('mizan.'))]
    assert intact(load)
    keys = [p for p in load if p.parameters.get('keystone')]
    assert len(keys)==230
    for key in keys+[next(p for p in load if p.parameters.get('part')==tag) for tag in ('shell','scale','belt','mater','pointer','rete','float','fork','pivot','gnomon')]:
        assert not intact([p for p in load if p is not key])
    for tag in ('apron','walk','rill','meridian','tread','inlet_tile','race','pool','dais'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 any(a<X+r-.001 and b>X+l+.001 and c<origin(m)+end-.001 and d>origin(m)+start+.001 and
                     abs(_hi(p)[1]-m.y_f-y)<1e-5 for (a,_,c),(b,_,d) in [boxes[i]]
                     for l,r,y,start,end,h in lanes()))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='mizan' and not ok, tag
        members.insert(i,p)
    # Exercise every clearance envelope in a single sweep.
    blocked = boxes.copy()
    for l,r,y,start,end,h in lanes():
        x,z,f = X+(l+r)/2,origin(m)+(start+end)/2,m.y_f+y+h/2
        blocked.append(((x-.05,f,z-.05),(x+.05,f+.05,z+.05)))
    assert len(list(faults(m,blocked))) == len(list(lanes()))
    from core.architecture.mizan import dial
    import numpy as np
    noon, evening = ({(tag,i): mesh.centroid for tag,i,mesh,_ in dial(hour)} for hour in (12,18))
    for key,(x,y,z) in noon.items():
        expected = (x,y,z) if key[0]=='mater' else (y,-x,z)
        assert np.allclose(evening[key],expected)


def test_qalam():
    from core.architecture.qalam import RISE, X, faults, intact, origin, lanes
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'qalam': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert result.quality.status == 'pass' and len(members)>10000, [str(c)[:400] for c in result.quality.checks if c.status == 'fail']
    load = [p for p in members if 'qalam' in p.parameters or
            (p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('qalam.'))]
    assert intact(load)
    keys = [p for p in load if p.parameters.get('keystone')]
    assert len(keys)==165
    for key in keys+[next(p for p in load if p.parameters.get('part')==tag) for tag in ('shell','belt','spindle','cam','pestle','felloe','float','arm','shoe','tappet')]:
        assert not intact([p for p in load if p is not key])
    for tag in ('entry','workfloor','flume','step','stair','inlet_tile','runoff','tailwater','dais'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 any(a<X+r-.001 and b>X+l+.001 and c<origin(m)+end-.001 and d>origin(m)+start+.001 and
                     abs(_hi(p)[1]-m.y_f-y)<1e-5 for (a,_,c),(b,_,d) in [boxes[i]]
                     for l,r,y,start,end,h in lanes()))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='qalam' and not ok, tag
        members.insert(i,p)
    # Exercise every clearance envelope in a single sweep.
    blocked = boxes.copy()
    for l,r,y,start,end,h in lanes():
        x,z,f = X+(l+r)/2,origin(m)+(start+end)/2,m.y_f+y+h/2
        blocked.append(((x-.05,f,z-.05),(x+.05,f+.05,z+.05)))
    assert len(list(faults(m,blocked))) == len(list(lanes()))


def test_fidda():
    from core.architecture.fidda import RISE, X, faults, intact, origin, lanes
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'fidda': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert result.quality.status == 'pass' and len(members)>10000, [str(c)[:400] for c in result.quality.checks if c.status == 'fail']
    load = [p for p in members if 'fidda' in p.parameters or
            (p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('fidda.'))]
    assert intact(load)
    keys = [p for p in load if p.parameters.get('keystone')]
    assert len(keys)==163
    from dataclasses import replace
    for key in keys:
        if key.parameters["opening_id"].startswith("fidda.span."):
            x,y,z = key.position
            moved = replace(key, position=(x+.25,y,z))
            assert not intact([moved if p is key else p for p in load])
    for key in keys+[next(p for p in load if p.parameters.get('part')==tag) for tag in ('shell','belt','spindle','cam','pestle','felloe','float','arm','shoe','tappet')]:
        assert not intact([p for p in load if p is not key])
    for tag in ('entry','works','flume','step','road','inlet_tile','tail','wash','abutment'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 any(a<X+r-.001 and b>X+l+.001 and c<origin(m)+end-.001 and d>origin(m)+start+.001 and
                     abs(_hi(p)[1]-m.y_f-y)<1e-5 for (a,_,c),(b,_,d) in [boxes[i]]
                     for l,r,y,start,end,h in lanes()))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='fidda' and not ok, tag
        members.insert(i,p)
    # Exercise every clearance envelope in a single sweep.
    blocked = boxes.copy()
    for l,r,y,start,end,h in lanes():
        x,z,f = X+(l+r)/2,origin(m)+(start+end)/2,m.y_f+y+h/2
        blocked.append(((x-.05,f,z-.05),(x+.05,f+.05,z+.05)))
    assert len(list(faults(m,blocked))) == len(list(lanes()))


def test_saah():
    from core.architecture.saah import RISE, X, faults, intact, origin, lanes
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'saah': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert result.quality.status == 'pass' and len(members)>10000, [str(c)[:400] for c in result.quality.checks if c.status == 'fail']
    load = [p for p in members if 'saah' in p.parameters or
            (p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('saah.'))]
    moving = [p for p in members if 'seat_at' in p.parameters]
    load.extend(moving)
    assert intact(load)
    keys = [p for p in load if p.parameters.get('keystone')]
    assert len(keys)==49
    from dataclasses import replace
    for key in moving:
        x,y,z = key.position
        moved = replace(key, position=(x+.25,y,z))
        assert not intact([moved if p is key else p for p in load])
    for key in keys+moving+[p for p in load if p.parameters.get('part')=='pulley']+[
            next(p for p in load if p.parameters.get('part')==tag) for tag in ('shell','belt','citrus')]:
        assert not intact([p for p in load if p is not key])
    for tag in ('entry','court','dais','inlet_tile','joint','branch','supply','canal','pool','stair','walk'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 any(a<X+r-.001 and b>X+l+.001 and c<origin(m)+end-.001 and d>origin(m)+start+.001 and
                     abs(_hi(p)[1]-m.y_f-y)<1e-5 for (a,_,c),(b,_,d) in [boxes[i]]
                     for l,r,y,start,end,h in lanes()))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='saah' and not ok, tag
        members.insert(i,p)
    # Exercise every clearance envelope in a single sweep.
    blocked = boxes.copy()
    for l,r,y,start,end,h in lanes():
        x,z,f = X+(l+r)/2,origin(m)+(start+end)/2,m.y_f+y+h/2
        blocked.append(((x-.05,f,z-.05),(x+.05,f+.05,z+.05)))
    assert len(list(faults(m,blocked))) == len(list(lanes()))


def test_thalj():
    from core.architecture.thalj import RISE, X, faults, intact, origin, lanes
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'thalj': True})
    result = build(request)
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    doc = result.document
    doc.metadata.clear()
    members = doc.placements
    boxes = [(_lo(p),_hi(p)) for p in members]
    assert not list(faults(m,boxes)), list(faults(m,boxes))[:5]
    assert result.quality.status == 'pass' and len(members)>10000, [str(c)[:400] for c in result.quality.checks if c.status == 'fail']
    load = [p for p in members if 'thalj' in p.parameters or
            (p.parameters.get('keystone') and str(p.parameters.get('opening_id')).startswith('thalj.'))]
    assert intact(load)
    keys = [p for p in load if p.parameters.get('keystone')]
    assert len(keys)==31
    from dataclasses import replace
    samples = [next(p for p in load if p.parameters.get('part')==tag)
               for tag in ('course','cell','eye','liner','straw','skin','snow','hood','vent')]
    for key in samples:
        x,y,z = key.position
        moved = replace(key, position=(x+.25,y,z))
        assert not intact([moved if p is key else p for p in load])
    for key in keys+samples:
        assert not intact([p for p in load if p is not key])
    for tag in ('entry','quay','bridge','inlet_tile','frost','tail','tread'):
        i = next(i for i,p in enumerate(members) if p.parameters.get('part')==tag and
                 any(a<X+r-.001 and b>X+l+.001 and c<origin(m)+end-.001 and d>origin(m)+start+.001 and
                     abs(_hi(p)[1]-m.y_f-y)<1e-5 for (a,_,c),(b,_,d) in [boxes[i]]
                     for l,r,y,start,end,h in lanes()))
        p = members.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code=='thalj' and not ok, tag
        members.insert(i,p)
    # Exercise every clearance envelope in a single sweep.
    blocked = boxes.copy()
    for l,r,y,start,end,h in lanes():
        x,z,f = X+(l+r)/2,origin(m)+(start+end)/2,m.y_f+y+h/2
        blocked.append(((x-.05,f,z-.05),(x+.05,f+.05,z+.05)))
    assert len(list(faults(m,blocked))) == len(list(lanes()))
