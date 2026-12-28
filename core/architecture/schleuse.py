"""Schleuse: three radial flood barriers below the Chainhaven quays."""
from collections import Counter
from math import atan2, cos, sin, hypot

import trimesh

from .grammar import Bounds, paved_below
from .historic import Voids


HEADS = (92, 116, 140)


def sector(c, z, s, bed):
    # The two leaves meet on the centreline. All staves describe one
    # circle about the downstream pintle; the radial stays take the thrust.
    radius = hypot(7, 6)
    sweep = atan2(7, 6)

    def point(i, y):
        a = sweep*i/24
        return (s*(7-radius*sin(a)), y, z+6-radius*cos(a))

    def rod(kind, i, a, b, r):
        m = trimesh.creation.cylinder(r, segment=[a,b], sections=16)
        c.mesh('bridge_pin', m, sluice=(z,s,kind,i))

    rod('journal',0,(7*s,bed-2,z+6),(7*s,1,z+6),.32)
    for i in range(24):
        a,b = point(i,0),point(i+1,0)
        m = trimesh.creation.box((radius*sweep/24,1-bed,.26))
        m.apply_transform(trimesh.transformations.rotation_matrix(s*sweep*(i+.5)/24,[0,1,0]))
        m.apply_translation(((a[0]+b[0])/2,(1+bed)/2,(a[2]+b[2])/2))
        c.mesh('bridge_leaf',m,sluice=(z,s,'stave',i))
    for j,y in enumerate((bed+.45,.5)):
        for i in range(0,25,6):
            rod('stay', (j,i), (7*s,y,z+6),point(i,y),.14)
        for i in range(24):
            rod('band',(j,i),point(i,y),point(i+1,y),.1)
    # Tangent haul line, sheave between stone cheeks, hanging granite drop.
    for d in (-.55,.55):
        c.run('pilaster','x',9*s,z+d,1,0,5.6,.45)
    c.mesh('bridge_pin',trimesh.creation.cylinder(.6,.5,sections=40).apply_translation((9*s,5,z)),
           sluice=(z,s,'wheel',0))
    rod('axle',0,(9*s,5,z-.9),(9*s,5,z+.9),.16)
    rod('haul',0,(.1*s,1,z),(8.72*s,5.53,z),.06)
    rod('return',0,(9.6*s,5,z),(9.6*s,2.6,z),.06)
    c.add('bridge_socket',(9.6*s,1.9,z),(1.1,1.4,.6),sluice=(z,s,'drop',0))


def crossing(c,z):
    h = z+10
    for i in range(8):
        c.arch_head('keep_wall','x',0,h-1.75+.5*i,.5,7,1.6,1,
                    voussoir_role='chamber_wedge',head_ring=(z,i))
    for s in (-1,1):
        v = Voids(0)
        v.arch(0,2,0,3,.66,f'quay:{z}:{s}','gate_arch')
        c.run('gate_tower','x',12.5*s,h,11,0,9.6,4,v,head_ring=(z,s,'quay'))
        for i in range(50):
            a,y = h+2+i*.32,10-i*.2
            if i<49:
                c.run('plinth','x',16*s,a+.16,2,0,y-.2,.32)
            c.member('drum_step',16*s-1,16*s+1,y-.2,y,a,a+.32,sluice=(z,s,'rise',i))
            for d in (-1,1):
                c.run('parapet','x',16*s+d*1.2,a+.16,.4,y-.2,y+.8,.32)
        for u in (-1,1):
            x = 18*s
            c.run('mural_tower','x',x,h+u*1.5,2,9.6,17,1)
        c.run('mural_tower','z',h,18.5*s,2,9.6,17,1)
        c.slab('tower_deck',18*s-1.3,18*s+1.3,h-2.3,h+2.3,17,17.4)
        c.battlement(18*s-1.3,18*s+1.3,h-2.3,h+2.3,17.4,.75,1,.46)
        c.banner(18*s,h,17.4)
    c.slab('wall_walk',-17,17,h-2,h+2,9.6,10,head_floor=z)
    for d in (-1,1):
        v = Voids(10)
        for j in range(-5,6):
            v.arch(2.65*j,1,10.8,13,.28,f'watch:{z}:{d}:{j}','window_arch')
        c.run('gate_tower','x',0,h+1.65*d,30,10,14.4,.7,v,watch_head=(z,d))
    for i in range(60):
        c.arch_head('keep_wall','z',h,-14.75+i*.5,.5,1.3,13,.44,
                    voussoir_role='chamber_wedge',head_ring=(z,'roof',i))
    c.slab('tower_deck',-15,15,h-2,h+2,14.74,15.1)
    for d in (-1,1):
        c.run('gate_tower','x',0,h+1.65*d,30,14.4,14.74,.7)
        c.crenellate('merlon','x',-15,15,h+1.65*d,15.1,.62)


def schleuse(c):
    for i,(a,b) in enumerate(zip((86,*HEADS),(*HEADS,170))):
        bed = -4-2*i
        c.slab('bridge_bed',-20,20,a,b,-11,bed,basin=i)
        for s in (-1,1):
            for j in range(4):
                c.run('plinth','z',(a+b)/2,s*(7+3.25*(j+.5)),b-a,bed,-.4,3.25)
            c.slab('wall_walk',13.5*s-6.5,13.5*s+6.5,a,b,-.4,0,bank=(i,s))
            c.run('parapet','z',(a+b)/2,19.6*s,b-a,0,1,.8)
            c.crenellate('merlon','z',a,b,19.6*s,1,.8)
            if i:
                sector(c,a,s,bed+2)
        if i:
            crossing(c,a)


def keys(parts):
    for p in parts:
        d = p.parameters
        if 'sluice' in d:
            yield d['sluice']
        if d.get('keystone'):
            if 'head_ring' in d:
                yield d['head_ring']
            if 'watch_head' in d:
                yield d['opening_id']


def intact(parts):
    want = Counter()
    for z in HEADS:
        want.update((z,i) for i in range(8))
        want.update((z,'roof',i) for i in range(60))
        for s in (-1,1):
            want[z,s,'quay'] += 1
            want.update(f'watch:{z}:{s}:{j}' for j in range(-5,6))
            for k,n in [('rise',50),('stave',24),('journal',1),('wheel',1),('axle',1),
                        ('haul',1),('return',1),('drop',1)]:
                want.update((z,s,k,i) for i in range(n))
            for k,idx in [('stay',range(0,25,6)),('band',range(24))]:
                want.update((z,s,k,(j,i)) for j in range(2) for i in idx)
    return Counter(keys(parts)) == want


def lanes():
    def lane(x,w,y,a,b,height=2):
        return Bounds((x-w,y,a),(x+w,y+height,b))
    for s in (-1,1):
        yield lane(12.5*s,1,0,86,170)
    for j,z in enumerate(HEADS):
        yield lane(0,5,-6-2*j,z+7,z+20,7+2*j)
        yield lane(0,16.6,10,z+9.3,z+10.7)
        for s in (-1,1):
            yield lane(14.25*s,2.5,0,z+28,z+29.5)
            yield lane(16*s,.6,10,z+10,z+12)
            for i in range(50):
                yield lane(16*s,.6,10-i*.2,z+12+i*.32,z+12.32+i*.32)


def faults(boxes):
    from math import floor
    strips = {}
    for b in boxes:
        for k in range(max(86,floor(b.low[2])),floor(b.high[2])+1):
            strips.setdefault(k,[]).append(b)
    for lane in lanes():
        local = {id(b): b for k in range(floor(lane.low[2]),floor(lane.high[2])+1)
                 for b in strips.get(k,())}.values()
        near = [b for b in local if b.overlap(lane,0)>1e-5 and b.overlap(lane,2)>1e-5]
        if any(lane.intersects(b) for b in near) or not paved_below(lane,near):
            yield lane
