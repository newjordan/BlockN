from collections import Counter
import pytest

from core.architecture.concentric_castle import Bounds, approach, build_document, patrols


@pytest.fixture(scope='module')
def parts():
    return build_document().placements


def test_circuits_and_broken_decks(parts):
    boxes = list(map(Bounds.of, parts))
    assert len(boxes) >= 10000
    assert not list(patrols(boxes))
    for y in (6, 11):
        i = next(i for i, p in enumerate(parts) if p.role == 'chamber_board'
                 and abs(boxes[i].high[1]-y) < 1e-6)
        assert len(list(patrols(boxes[:i]+boxes[i+1:]))) == 1
    assert not list(approach(boxes))
    i = next(i for i, p in enumerate(parts) if p.role == "bridge")
    assert len(list(approach(boxes[:i]+boxes[i+1:]))) == 1


def test_vault_keys(parts):
    keys = Counter((p.parameters['vault'], p.parameters['bay']) for p in parts
                   if 'vault' in p.parameters and p.parameters.get('keystone'))
    expected = {('cistern', (i, j)) for i in range(4) for j in range(22)}
    assert keys == Counter(expected | {('chapel', i) for i in range(24)})


def test_great_tower(parts):
    from core.architecture.donjon import broken
    boxes = list(map(Bounds.of, parts))
    assert not list(broken(boxes))
    expected = Counter((base, j) for base in (0, 11) for j in range(25))

    def crowns(stones):
        return Counter(p.parameters['barrel'] for p in stones
                       if 'barrel' in p.parameters and p.parameters.get('keystone'))

    assert crowns(parts) == expected
    assert crowns([p for p in parts if p.parameters.get('barrel') != (11, 12)]) != expected
    damaged = [b for b, p in zip(boxes, parts) if p.parameters.get('rise') != 30]
    assert len(list(broken(damaged))) == 4
    assert len(list(broken(boxes+[Bounds((-1, 23, 18.5), (1, 24, 19.4))]))) == 1


def test_winch_houses(parts):
    from core.architecture.scarp import faults
    boxes = list(map(Bounds.of, parts))
    assert not list(faults(boxes))
    def keys(stones):
        return Counter(p.parameters['winch_vault'] for p in stones
                       if 'winch_vault' in p.parameters and p.parameters.get('keystone'))
    assert keys(parts) == Counter((s, j) for s in (-1, 1) for j in range(5))
    assert keys([p for p in parts if p.parameters.get('winch_vault') != (1, 2)]) != keys(parts)
    for s in (-1, 1):
        for run in ('haul', 'drop'):
            links = [p.parameters['link'] for p in parts if p.parameters.get('tackle') == (s, run)]
            assert len(links) >= 4 and links == list(range(len(links)))
        # A jam below the weight also blocks the service route.
        for x, z, count in ((s*4.95, -45.35, 1), (s*6.7, -43.68, 2), (s*8, -44, 1)):
            assert len(list(faults(boxes+[Bounds((x-.2, 1.4, z-.2), (x+.2, 1.8, z+.2))]))) == count
    assert len(list(faults([b for b in boxes if b.high[1] != -4]))) == 2


def test_soldiers_gallery(parts):
    from core.architecture.garrison import faults
    boxes = list(map(Bounds.of, parts))
    assert not list(faults(boxes))
    def ribs(ps):
        return Counter(p.parameters['diagonal'] for p in ps if 'diagonal' in p.parameters)
    assert ribs(parts) == Counter((z,s,i) for z in (-4,0,4) for s in (-1,1) for i in range(20))
    assert ribs([p for p in parts if p.parameters.get('diagonal') != (4,1,8)]) != ribs(parts)
    assert sorted(p.parameters['ward_bed'] for p in parts if 'ward_bed' in p.parameters
                  and p.parameters.get('keystone')) == list(range(10))
    for key, value in [('causeway', True), ('loft_rise', 9)]:
        assert list(faults([b for b,p in zip(boxes,parts) if p.parameters.get(key) != value]))
    for x,y,z in [(5,1,-17),(13,1,-11),(15,3,-13),(12,4,-17)]:
        assert list(faults(boxes+[Bounds((x,y,z),(x+.2,y+.2,z+.2))]))


def test_foregate(parts):
    from core.architecture.foregate import intact, faults
    assert intact(parts)
    boxes = list(map(Bounds.of,parts))
    assert not list(faults(boxes))
    for key in ('fore_ring','hood','bracket','reveal','fore_step','throat'):
        i = next(i for i,p in enumerate(parts) if key in p.parameters
                 and (key != 'fore_ring' or p.parameters.get('keystone')))
        assert not intact(parts[:i]+parts[i+1:])
        if key == 'fore_step':
            assert list(faults(boxes[:i]+boxes[i+1:]))
    for x,y,z in [(-25,6,-77.3),(-11,1,-87),(-18.7,5,-88.8),(-14,1,-82),(-22,8,-87)]:
        assert list(faults(boxes+[Bounds((x,y,z),(x+.2,y+.2,z+.2))]))


def test_marshal_cross(parts):
    from core.architecture.wardways import faults
    boxes = list(map(Bounds.of, parts))
    assert not list(faults(boxes))
    def keys(ps):
        return Counter(p.parameters['street_ring'] for p in ps
                       if 'street_ring' in p.parameters and p.parameters.get('keystone'))
    assert keys(parts) == Counter((axis,i) for axis,n in [('x',24),('z',16)] for i in range(n))
    assert keys([p for p in parts if p.parameters.get('street_ring') != ('x',8)]) != keys(parts)
    for street in ('spine','cross','upper','sortie','lower'):
        assert list(faults([b for b,p in zip(boxes,parts) if p.parameters.get('street') != street]))
    for x,y,z in [(0,1,-8),(-9,1,-17),(-2.7,1,-34),(-19,11,8.4),(-33,6,4.6)]:
        assert list(faults(boxes+[Bounds((x,y,z),(x+.2,y+.2,z+.2))]))


def test_siege_cistern(parts):
    from core.architecture.siege_cistern import faults
    boxes = list(map(Bounds.of, parts))
    assert not list(faults(boxes))
    for key, expected in [('bailiff_ring', range(25)),
                          ('throat_ring', [(i,j) for i in range(4) for j in range(-6,0)
                                           if i in (1,2) or j not in (-4,-3)])]:
        def keys(ps):
            return Counter(p.parameters[key] for p in ps if key in p.parameters
                           and p.parameters.get('keystone'))
        assert keys(parts) == Counter(expected)
        i = next(i for i,p in enumerate(parts) if key in p.parameters and p.parameters.get('keystone'))
        assert keys(parts[:i]+parts[i+1:]) != Counter(expected)
    for key, value in [('jetty',2), ('descent',13), ('descent',24)]:
        assert list(faults([b for b,p in zip(boxes,parts) if p.parameters.get(key) != value]))
    for x,y,z in [(-7.5,-6,-7),(7.5,.4,-7),(-13,-1,-12.5),(1,-4,-12.5),(2.5,-4,-10.5)]:
        assert list(faults(boxes+[Bounds((x,y,z),(x+.2,y+.2,z+.2))]))


def test_spur(parts):
    from core.architecture.horse_gate import faults
    boxes = list(map(Bounds.of, parts))
    assert not list(faults(boxes))

    def crowns(ps):
        return Counter(p.parameters['spur'] for p in ps
                       if 'spur' in p.parameters and p.parameters.get('keystone'))

    expected = Counter((s,i) for s in (-1,1) for i in range(24))
    assert crowns(parts) == expected
    for tag in [(-1,9),(1,23)]:
        i = next(i for i,p in enumerate(parts) if p.parameters.get('spur') == tag
                 and p.parameters.get('keystone'))
        assert crowns(parts[:i]+parts[i+1:]) != expected
    for key,value in [('hoof',(-1,8,1)),('hoof',(1,19,2)),('bascule',18)]:
        assert list(faults([b for p,b in zip(parts,boxes) if p.parameters.get(key) != value]))
    for x,y,z in [(-18,-3,-94),(-18,1,-102),(-23,2,-100),(-13,0,-108),
                  (-24,-.4,-119),(-13,-2,-117)]:
        assert list(faults(boxes+[Bounds((x,y,z),(x+.2,y+.2,z+.2))]))


def test_collar(parts):
    from core.architecture.water_gate import faults, intact
    boxes = list(map(Bounds.of, parts))
    assert not (errors := list(faults(boxes))), errors[:4]
    assert intact(parts)
    for tag in ('sea_ring', 'look_ring', 'sea_rise', 'tackle'):
        lost = next(p for p in parts if tag in p.parameters and
                    (not tag.endswith('ring') or p.parameters.get('keystone')) and
                    (tag != 'tackle' or p.parameters[tag] == (1,'boom')))
        assert not intact([p for p in parts if p is not lost])
    for tag, value in [('strand',(6,9)), ('sea_rise',(-1,21))]:
        assert list(faults([b for b,p in zip(boxes,parts) if p.parameters.get(tag) != value]))
    for x,y,z in [(-3,1,45),(3,-2,39),(0,-1,36),(8,4,32),(-10,7,43),
                  (10,7,47),(0,7,45),(-3,0,32),(3,0,31)]:
        assert list(faults(boxes+[Bounds((x,y,z),(x+.2,y+.2,z+.2))]))


def test_solar(parts):
    from core.architecture.solar import faults, intact
    boxes = list(map(Bounds.of, parts))
    assert not (errors := list(faults(boxes))), errors
    assert intact(parts)
    for n in (0,1):
        lost = next(p for p in parts if p.parameters.get('solar_ring') == (n,17)
                    and p.parameters.get('keystone'))
        assert not intact([p for p in parts if p is not lost])
        assert list(faults([b for p,b in zip(parts,boxes) if p.parameters.get('solar_deck') != n]))
    for tag,value in [('solar_hood',(1,3)),('privy',0),('hearth',1),('solar_stack',8)]:
        assert not intact([p for p in parts if p.parameters.get(tag) != value])
    for x,y,z in [(-16.2,-1,2),(-16.2,6,5),(-16.2,15,8),(-16.2,24,11),
                  (-9,1,-2),(-9,12,-2),(-9,23,-2),(-14,12,5),(-14,1,8)]:
        assert list(faults(boxes+[Bounds((x,y,z),(x+.2,y+.2,z+.2))]))


def test_remount(parts):
    from core.architecture.remount import faults, intact
    yard = [p for p in parts if p.position[2] < -120]
    boxes = list(map(Bounds.of, yard))
    assert intact(yard)
    assert not (errors := list(faults(boxes))), errors[:5]
    for tag in ('stable_ring','road_arch','stall_wall','manger','hay_road'):
        lost = next(p for p in yard if tag in p.parameters and
                    (tag in ('manger','hay_road') or p.parameters.get('keystone')))
        assert not intact([p for p in yard if p is not lost])
    for tag,value in [('hay_road',(12,2)),('hay_turn',True),('hay_floor',11),('hay_floor',-11)]:
        assert list(faults([b for p,b in zip(yard,boxes) if p.parameters.get(tag) != value]))
    for x,y,z in [(-18,2,-133),(-18,-2,-138),(-7,5,-135),(-29,5,-155),
                  (-26,-2,-130.5),(-10,-2,-151.5),(-7,-2,-156),(-23,-1,-121)]:
        assert list(faults(boxes+[Bounds((x,y,z),(x+.2,y+.2,z+.2))]))


def test_manchet(parts):
    from core.architecture.bakehouse import intact, faults
    yard = [p for p in parts if p.position[2] < -159]
    boxes = list(map(Bounds.of,yard))
    assert len(yard) > 10000 and intact(yard)
    assert not (errors := list(faults(boxes))), errors[:3]
    for p in yard:
        d = p.parameters
        if d.get('keystone') and any(t in d for t in ('bake_key','flour_key','apron')):
            assert not intact([q for q in yard if q is not p])
    for tag,value in [('sole',4),('dole',11),('turning',True),('cart',(14,2))]:
        assert list(faults([b for p,b in zip(yard,boxes) if p.parameters.get(tag)!=value]))
    probes = [(-29,-2,-180),(-7,5,-179),(-18,1,-178),(-20,5,-201),(-9,-2,-205)]
    for x in (-30,-22,-14,-6):
        probes.extend([(x,-1.9,-208),(x,-1,-212.8),(x,7,-213.3)])
    for x,y,z in probes:
        assert list(faults(boxes+[Bounds((x,y,z),(x+.15,y+.15,z+.15))]))


def test_chainhaven(parts):
    from core.architecture.chainhaven import intact, faults
    local = [p for p in parts if p.position[2]>38]
    boxes = list(map(Bounds.of,local))
    assert intact(local)
    assert not (errors := list(faults(boxes))), errors[:4]
    for p in local:
        d = p.parameters
        if ('haven_ring' in d and d.get('keystone') or 'sinker' in d or 'sheave' in d
                or 'quay_step' in d or 'tackle' in d and d['tackle'][1]!='boom'):
            assert not intact([q for q in local if q is not p])
    for s in (-1,1):
        for tag,key in [('quay',s),('quay_step',(s,12,1))]:
            assert list(faults([b for p,b in zip(local,boxes) if p.parameters.get(tag)!=key]))
        for u,y,z in [(16,7,43),(16,4,49),(16,1,61),(13.5,1,66),(10.72,.6,71),
                      (16,1,71),(19.45,1,74),(10,1,82),(3,-2,58),(3,-2,80)]:
            x = s*u
            assert list(faults(boxes+[Bounds((x,y,z),(x+.1,y+.1,z+.1))]))


def test_steinkran(parts):
    from core.architecture.kran import intact, faults
    local = [p for p in parts if p.position[0]>18 and 3<p.position[2]<21]
    boxes = list(map(Bounds.of,local))
    assert not (errors := list(faults(boxes))), errors
    critical = [p for p in local if any(k in p.parameters for k in ('drive','lift_step','tackle'))
                or 'kran_ring' in p.parameters and p.parameters.get('keystone')]
    assert intact(critical)
    for lost in critical:
        assert not intact([p for p in critical if p is not lost])
    for tag,key in [('landing',True),('towpath',True),('span_floor',36),('span_floor',22),('passage',22),('passage',36)]:
        assert list(faults([b for p,b in zip(local,boxes) if p.parameters.get(tag)!=key]))
    for x,y in [(21,12),(23,11),(28,9),(32,7),(35,7),(38,7),(42,7),(51,7),
                (46,-7),(46,5),(46,8),(48,1),(53,-8),(63,-8),(24,1),(28,1),(32,1),(38,1)]:
        assert list(faults(boxes+[Bounds((x,y,12),(x+.1,y+.1,12.1))]))


def test_tallage(parts):
    from core.architecture.tallage import keys, intact, faults
    local = [p for p in parts if p.position[0]>=-1 and p.position[2]<-191]
    boxes = list(map(Bounds.of,local))
    assert len(local)>10000 and not (errors := list(faults(boxes))), errors[:3]
    critical = [p for p in local if list(keys([p]))]
    assert len(critical)==373 and intact(critical)
    for lost in critical:
        assert not intact([p for p in critical if p is not lost])
    for tag,value in [('clerk',1),('clerk',-1),('porch',1),('porch',-1),('toll',True),('bridge_row',28)]:
        assert list(faults([b for p,b in zip(local,boxes) if p.parameters.get(tag)!=value]))
    probes = [(5,-1,0),(27,-1,0),(16,5,0)]
    for s in (-1,1):
        probes.extend((3.5+5*i,-2,s*3.5) for i in range(6))
        probes.extend((x,y,z*s) for x,y,z in [(16,-2,6),(12,0,12),(23,5,12),(23.5,5,10),(7,5,4),(25,5,4)])
    for x,y,z in probes:
        assert list(faults(boxes+[Bounds((x,y,z-205),(x+.1,y+.1,z-204.9))]))


def test_schleuse(parts):
    from core.architecture.schleuse import HEADS, keys, intact, faults
    local = [p for p in parts if p.position[2]>86]
    boxes = list(map(Bounds.of,local))
    assert len(local)>10000 and not (errors := list(faults(boxes))), errors[:3]
    critical = [p for p in local if list(keys([p]))]
    assert len(critical)==1104 and intact(critical)
    for lost in critical:
        assert not intact([p for p in critical if p is not lost])
    for tag,values in [('bank',[(i,s) for i in range(4) for s in (-1,1)]),
                       ('head_floor',HEADS),('basin',range(1,4))]:
        for value in values:
            assert list(faults([b for p,b in zip(local,boxes) if p.parameters.get(tag)!=value]))
    for i,z in enumerate(HEADS):
        for x,y,d in [(0,-5-2*i,11),(0,11,10),(12,1,10),(-12,1,10),
                      (16,6,20),(-16,6,20),(14,1,29),(-14,1,29)]:
            assert list(faults(boxes+[Bounds((x,y,z+d),(x+.1,y+.1,z+d+.1))]))


def test_multure(parts):
    from core.architecture.multure import keys, intact, faults
    local = [p for p in parts if p.position[0]>33 and p.position[2]<-169]
    boxes = list(map(Bounds.of,local))
    assert len(local)>10000 and not (errors := list(faults(boxes))), errors[:3]
    assert len({p.parameters.get('grain_bin') for p in local if 'grain_bin' in p.parameters})==36
    critical = [p for p in local if list(keys([p]))]
    assert len(critical)==374 and intact(critical)
    for lost in critical:
        assert not intact([p for p in critical if p is not lost])
    for tag in ['span','mill',*((s,k) for s in (-1,1) for k in range(4))]:
        assert list(faults([b for p,b in zip(local,boxes) if p.parameters.get('grain_floor')!=tag]))
    probes = [(49,-2,0),(76,-1,0),(96,1,0)]
    for s in (-1,1):
        probes.extend((107,1+2*k,s*(11+7*k)) for k in range(4))
        probes.extend((107,2+2*k,s*(14+7*k)) for k in range(3))
    for x,y,z in probes:
        assert list(faults(boxes+[Bounds((x,y,z-205),(x+.1,y+.1,z-204.9))]))


def test_marstall(parts):
    from core.architecture.marstall import keys, expected, faults, lanes
    local = [p for p in parts if p.position[0]>119 and p.position[2]<-180]
    boxes = list(map(Bounds.of,local))
    assert len(local)>10000 and not (errors := list(faults(boxes))), errors[:3]
    critical = [p for p in local if list(keys([p]))]
    want = expected()
    assert len(critical)==1240 and Counter(keys(critical))==want
    for lost in critical:
        assert Counter(keys(p for p in critical if p is not lost))!=want
    for tag in ['span','turn','entry','exit','boxes','under']:
        assert list(faults([b for p,b in zip(local,boxes) if p.parameters.get('ride_floor')!=tag]))
    for lane in lanes():
        mid = tuple((a+b)/2 for a,b in zip(lane.low,lane.high))
        assert lane in list(faults(boxes+[Bounds(mid,tuple(x+.1 for x in mid))]))


def test_backburg(parts):
    from core.architecture.backburg import expected, faults, keys, lanes
    local = [p for p in parts if p.position[0]>225]
    boxes = list(map(Bounds.of,local))
    assert len(local)>10000 and not (errors := list(faults(boxes))), errors[:3]
    critical = [p for p in local if list(keys([p]))]
    want = expected()
    assert len(critical)==1726 and Counter(keys(critical))==want
    for lost in critical:
        assert Counter(keys(p for p in critical if p is not lost))!=want
    for tag in {p.parameters['loaf'] for p in local if 'loaf' in p.parameters}:
        assert next(faults([b for p,b in zip(local,boxes) if p.parameters.get('loaf')!=tag]),None)
    for lane in lanes():
        mid = tuple((a+b)/2 for a,b in zip(lane.low,lane.high))
        assert lane in list(faults(boxes+[Bounds(mid,tuple(x+.1 for x in mid))]))


def test_felsenwerk(parts):
    from core.architecture.felsenwerk import faults, keys, lanes
    local = [p for p in parts if p.position[0] >= 298]
    boxes = list(map(Bounds.of,local))
    assert len(local)>10000 and not (errors := list(faults(boxes))), errors[:3]
    critical = [p for p in local if list(keys([p]))]
    want = Counter(keys(critical))
    assert len(critical)==len(want)==1061
    assert sum(isinstance(k,str) for k in want)==48
    assert all(('rise',x,j) in want for x,n in [(326,40),(342,20),(358,20)] for j in range(n))
    for lost in critical:
        assert Counter(keys(p for p in critical if p is not lost))!=want
    for tag in ['link','turn','street',326,342,358,-326,-342,-358]:
        assert next(faults([b for p,b in zip(local,boxes) if p.parameters.get('battery_floor')!=tag]),None)
    for lane in lanes():
        mid = tuple((a+b)/2 for a,b in zip(lane.low,lane.high))
        nearby = [b for b in boxes if b.overlap(lane,0) and b.overlap(lane,2)]
        obstruction = Bounds(mid,tuple(x+.1 for x in mid))
        assert lane in list(faults(nearby+[obstruction]))


def test_flutburg(parts):
    from core.architecture.flutburg import STAGES, faults, keys, lanes
    local = [p for p in parts if p.position[0]>366]
    boxes = list(map(Bounds.of,local))
    assert len(local)>10000 and not (errors := list(faults(boxes))), errors[:3]
    critical = [p for p in local if list(keys([p]))]
    want = Counter(keys(critical))
    assert len(critical)==len(want)==624
    assert sum(isinstance(k,str) for k in want)==66
    for a,h in STAGES:
        assert all((a,j) in want for j in range(12))
        assert all((a+18,s,'weight') in want for s in (-1,1))
        for field,tag in [('guard',(a+18,0)),('guard',(a+18,1)),('spill',(a,8))]:
            assert next(faults([b for p,b in zip(local,boxes) if p.parameters.get(field)!=tag]),None)
    for lost in critical:
        assert Counter(keys(p for p in critical if p is not lost))!=want
    for lane in lanes():
        mid = tuple((a+b)/2 for a,b in zip(lane.low,lane.high))
        nearby = [b for b in boxes if b.overlap(lane,0)>0 and b.overlap(lane,2)>0]
        assert lane in list(faults(nearby+[Bounds(mid,tuple(x+.1 for x in mid))]))


def test_erzfall_damage():
    from core.architecture.erzfall import build_document, faults, lanes, fall
    stones = build_document().placements
    boxes = list(map(Bounds.of, stones))
    assert len(stones)>10000 and not list(faults(boxes))
    for lane in lanes():
        assert lane in list(faults(boxes+[lane]))
    for i in range(4):
        assert next(faults([b for b,p in zip(boxes,stones) if p.parameters.get('escort')!=i]),None)
    arches = [p for p in stones if p.parameters.get('unit')=='voussoir']
    def rings(parts):
        return Counter(p.parameters['host_id'] for p in parts if p.parameters['keystone'])
    expected = rings(arches)
    assert len(expected)==sum(expected.values())==93
    for lost in arches:
        if lost.parameters['keystone']:
            assert rings(p for p in arches if p is not lost)!=expected
    # Test actual contact between successive sloping beds, not just their IDs.
    for s in (-1,1):
        beds = [b for b,p in zip(boxes,stones) if (tag:=p.parameters.get('chute')) and tag[0]==s and tag[2]=='sole']
        def continuous(chain):
            return (chain[0].low[0]==-56 and chain[-1].high[0]==-18 and
                    all(a.high[0]==b.low[0] and a.low[1]+.25==b.high[1]==fall(b.low[0])
                        for a,b in zip(chain,chain[1:])))
        assert len(beds)==19 and continuous(beds)
        for i in range(len(beds)):
            assert not continuous(beds[:i]+beds[i+1:])
        for j in range(6):
            parts = {k:b for b,p in zip(boxes,stones) if (tag:=p.parameters.get('press')) and tag[:2]==(s,j) for k in [tag[2]]}
            assert parts['hammer'].high[1]==pytest.approx(parts['rod'].low[1])
            assert parts['lug'].low[1]==pytest.approx(parts['cam'].high[1])


def test_brotstein_damage():
    from core.architecture.brotstein import build_document, faults, lanes
    parts = build_document().placements
    boxes = list(map(Bounds.of, parts))
    assert len(parts)>10000 and not list(faults(boxes))
    for lane in lanes():
        local = [b for b in boxes if lane.overlap(b,0)>0 and lane.overlap(b,2)>0]
        assert lane in list(faults(local+[lane]))
    for key,n in [('rise',30),('road',5)]:
        tags = {p.parameters[key] for p in parts if key in p.parameters}
        assert len(tags)==n
        for lost in tags:
            assert next(faults([b for p,b in zip(parts,boxes) if p.parameters.get(key)!=lost]),None)
    keys = [p for p in parts if p.parameters.get('keystone')]
    assert len(keys)==114
    assert len({p.parameters['oven'] for p in keys if 'oven' in p.parameters})==48
    for lost in keys:
        assert len({p.parameters['host_id'] for p in keys if p is not lost})==113
    cages = {p.parameters['lift']:b for p,b in zip(parts,boxes) if 'lift' in p.parameters}
    def suspended(chain):
        for s in (-1,1):
            for t in (-1,1):
                deck = chain.get((s,t,'deck'))
                for j in (-1,1):
                    rod = chain.get((s,t,j))
                    if not deck or not rod or abs(rod.low[1]-deck.high[1])>1e-5 or rod.high[1]!=pytest.approx(14):
                        return False
                    if min(rod.overlap(deck,a) for a in (0,2))<.15:
                        return False
        return True
    assert suspended(cages)
    for lost in cages:
        assert not suspended({k:v for k,v in cages.items() if k!=lost})


def test_sielstein_damage():
    from core.architecture.sielstein import build_document, connected, faults, lanes
    ps = build_document().placements
    boxes = list(map(Bounds.of,ps))
    assert len(ps)>10000 and not list(faults(boxes))
    keys = [p for p in ps if p.parameters.get('keystone')]
    assert {p.parameters['barrel'] for p in keys if 'barrel' in p.parameters}==set(range(20))
    assert len(keys)==72
    for lost in keys:
        assert len({p.parameters['host_id'] for p in keys if p is not lost})==71
    drive = {p.parameters[k]:b for p,b in zip(ps,boxes) for k in ('pump','leaf') if k in p.parameters}
    assert len(drive)==38 and connected(drive)
    for lost in drive:
        assert not connected({k:b for k,b in drive.items() if k!=lost})
    walks = [(p.parameters.get('walk'),b) for p,b in zip(ps,boxes) if b.low[0]<2 and abs(b.low[2])<10]
    tags = {t for t,b in walks if t}
    assert len(tags)==67
    for lost in tags:
        assert next(faults([b for t,b in walks if t!=lost]))
    for lane in lanes():
        assert lane in list(faults([b for _,b in walks]+[lane]))


def test_spital_damage():
    from core.architecture.spital import build_document, lanes, faults
    ps = build_document().placements
    boxes = list(map(Bounds.of,ps))
    assert len(ps)>10000 and not list(faults(boxes))
    keys = [p.parameters for p in ps if p.parameters.get('keystone')]
    assert len(keys)==241
    assert {p['infirmary'] for p in keys if p.get('rib')}==set(range(0,26,6))
    assert {p['cistern'] for p in keys if 'cistern' in p}=={(z,i) for z in (-6,0,6) for i in range(26)}
    for lost in keys:
        assert len({p['host_id'] for p in keys if p is not lost})==240
    near = [(p.parameters,b) for p,b in zip(ps,boxes) if b.low[1]<8.4 and b.high[1]>0 and abs(b.low[2])<20]
    for lane in lanes():
        local = [b for _,b in near if lane.overlap(b,0)>0 and lane.overlap(b,2)>0]
        assert lane in faults(local+[lane])
    tags = {p['landing'] for p,_ in near if 'landing' in p}
    assert len(tags)==8
    for tag in tags:
        assert next(faults([b for p,b in near if p.get('landing')!=tag]))
    # Check both sloping end planes from mesh vertices, not just the AABB crown.
    strips = {p.parameters['incline']:p for p in ps if 'incline' in p.parameters and p.role=='bridge'}
    assert len(strips)==168
    def continuous(parts):
        for k in range(3):
            for i in range(14):
                for j in range(4):
                    p = parts.get((k,i,j,'bridge'))
                    if not p:
                        return False
                    corners = {tuple(round(a+b*c,5) for a,b,c in zip(p.position,p.dimensions,v))
                               for v in p.parameters['vertices']}
                    for u in (i,i+1):
                        for z in (j-2,j-1):
                            if (-67+20*k+u,round(2*k+u/7,5),z) not in corners:
                                return False
        return True
    assert continuous(strips)
    for key in strips:
        assert not continuous({k:v for k,v in strips.items() if k!=key})
    cots = {p['cot']:b for p,b in near if 'cot' in p}
    beds = {k[:-1] for k in cots if k[-1]=='bed'}
    assert len(beds)==36
    def supported(parts):
        for k in beds:
            deck,pad = parts.get((*k,'bed')),parts.get((*k,'pad'))
            if not deck or not pad or abs(deck.high[1]-pad.low[1])>1e-5:
                return False
            for s in (-1,1):
                for t in (-1,1):
                    leg = parts.get((*k,s,t))
                    if not leg or abs(leg.high[1]-deck.low[1])>1e-5 or min(leg.overlap(deck,a) for a in (0,2))<.15:
                        return False
        return True
    assert supported(cots)
    for key in cots:
        assert not supported({k:v for k,v in cots.items() if k!=key})


def test_tauben_post_roads_and_dispatch_vault_damage():
    from core.architecture.tauben import build_document, lanes, faults, slopes
    ps = build_document().placements
    boxes = list(map(Bounds.of,ps))
    assert len(ps)>10000 and not list(faults(boxes))
    assert len(list(lanes()))==78
    for lane in lanes():
        local = [b for b in boxes if lane.overlap(b,0)>0 and lane.overlap(b,2)>0]
        assert lane in faults(local+[lane])
    for apron in ['hall']+[(s,h) for s in (-1,1) for h in (2,4,6)]:
        assert next(faults([b for p,b in zip(ps,boxes) if p.parameters.get('apron')!=apron]))

    # Check actual top-edge joins even on the two reverse-pitched returns.
    strips = {p.parameters['road']:p for p in ps if 'road' in p.parameters}
    expected = {}
    for s in (-1,1):
        for axis,start,cross,d,y in slopes(s):
            n = 8 if y else 12
            for i in range(n):
                for j in range(4):
                    corners = set()
                    for k in (i,i+1):
                        for l in (j-2,j-1):
                            pt = (start+k*d,round(y+2*k/n,5),cross+l)
                            corners.add(pt if axis=='x' else pt[::-1])
                    expected[s,y,i,j] = corners
    actual = {key:{tuple(round(a+b*v,5) for a,b,v in zip(p.position,p.dimensions,vertex))
                   for vertex in p.parameters['vertices']} for key,p in strips.items()}

    def joined(parts):
        return all(points <= parts.get(key,set()) for key,points in expected.items())

    assert len(actual)==224 and joined(actual)
    for key in actual:
        assert not joined({k:v for k,v in actual.items() if k!=key})

    crowns = {p.parameters['barrel']:b for p,b in zip(ps,boxes)
              if p.parameters.get('keystone') and 'barrel' in p.parameters}

    def closed(parts):
        for s in (-1,0,1):
            for i in range(30):
                b = parts.get((s,i))
                if not b or abs(b.high[1]-(17 if s else 23))>1e-5:
                    return False
                if abs(b.low[0]+18-i)>1e-5 or abs(b.high[0]+17-i)>1e-5:
                    return False
                if not b.low[2]<6.25*s<b.high[2]:
                    return False
        return True

    assert closed(crowns)
    for key in crowns:
        assert not closed({k:v for k,v in crowns.items() if k!=key})
    perches = {p.parameters['perch'] for p in ps if 'perch' in p.parameters}
    assert len(perches)==30 and len({k[:2] for k in perches})==5


def test_reitburg_mounted_route_and_radial_arch_damage():
    from core.architecture.reitburg import build_document, lanes, faults
    ps = build_document().placements
    boxes = list(map(Bounds.of,ps))
    assert len(ps)>10000 and not list(faults(boxes))
    assert len(list(lanes()))==121
    for i,lane in enumerate(lanes()):
        local = [b for b in boxes if lane.overlap(b,0)>1e-5 and lane.overlap(b,2)>1e-5]
        assert list(faults(local+[lane],[lane]))==[lane]
        if i<48:
            assert list(faults([b for b in local if b.high[1]<lane.low[1]-.01],[lane]))==[lane]

    joints = {}
    for p,b in zip(ps,boxes):
        meta = p.parameters
        if 'shoe' in meta:
            i,j = meta['shoe']
            assert b.high == pytest.approx((i-73,(i+1)/6,j-2))
            joints['shoe',i,j] = b
        if 'order' in meta:
            joints['order',*meta['order']] = b
        if 'passage' in meta and meta.get('keystone'):
            joints['barrel',meta['passage']] = b
    required = {('order',i,j) for i in range(24) for j in range(15)}
    required.update(('shoe',i,j) for i in range(48) for j in range(6))
    required.update(('barrel',i) for i in range(-66,-26) if i not in (-51,-50,-35,-34))

    def intact(parts):
        if parts.keys()!=required:
            return False
        for i in range(24):
            for j in range(14):
                a,b = parts['order',i,j],parts['order',i,j+1]
                if any(max(a.low[k],b.low[k])>min(a.high[k],b.high[k])+1e-5 for k in range(3)):
                    return False
        return True

    assert intact(joints)
    for key in required:
        saved = joints.pop(key)
        assert not intact(joints)
        joints[key] = saved
    for i in range(24):
        assert not intact(joints | {('order',i,7):lane})
