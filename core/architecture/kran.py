"""Steinkran — the east cliff windlass, from towpath to high ward."""
from collections import Counter
from math import tau, sin, cos
import trimesh
from .grammar import Bounds, paved_below
from .historic import Voids
from .scarp import chain


def windlass(c):
    for label,r,d,z in [('shaft',.32,14,12),('drum',.58,2,12),
                        ('lip',.74,.12,11),('lip',.74,.12,13)]:
        m = trimesh.creation.cylinder(r,d,sections=40)
        c.mesh('bridge_pin',m.apply_translation((47,11, z)),drive=(label,z))
    chain(c,(47.65,-9,12),(47.65,11,12),1,'lift')
    for z in (8,16):
        for i in range(80):
            a = tau*i/80
            def beam(radius,w,h,d,offset,kind):
                m = trimesh.creation.box((w,h,d))
                m.apply_transform(trimesh.transformations.rotation_matrix(a,[0,0,1]))
                m.apply_translation((47+radius*cos(a),11+radius*sin(a),z+offset))
                c.mesh('chamber_board',m,drive=(kind,z,i,offset))
            beam(4.55,.18,.36,2,0,'tread')
            for side in (-.9,.9):
                beam(4.31,.32,.34,.2,side,'rim')
                if i%8 == 0:
                    beam(2.2,4,.23,.2,side,'spoke')


def kran(c):
    c.slab('bridge_bed',40,64,5,19,-9.5,-9,towpath=True)
    for s in (-1,1):
        for axis,u,v,length in [('x',47,12+s*6.5,14),('z',12,47+s*6.5,12)]:
            holes = Voids(-9)
            if axis=='z':
                if s==1:
                    holes.arch(0,2,-9,-5,.6,'cargo','gate_arch')
                else:
                    holes.arch(0,1.6,6,9,.5,'transfer','gate_arch')
            for j in (-4,0,4):
                if axis=='x' and not j:
                    continue  # keep a full bearing for the axle
                holes.arch(j,.93,12,15,.4,f'kran:{axis}:{s}:{j}','window_arch')
            for j in (-4,4):
                holes.arch(j,.55,-5,2,.33,f'slit:{axis}:{s}:{j}','window_arch')
            c.run('gate_tower',axis,u,v,length,-9,17,1,holes,hoist=True)
        # Two carriage portals support the inner springing of the side vaults.
        x = 47+2.5*s
        holes = Voids(-9)
        holes.arch(0,1.85,-9,-5,.5,f'bed:{s}','gate_arch')
        c.run('inner_wall','z',12,x,12,-9,5.6,1,holes,hoist=True)
        for i in range(24):
            c.arch_head('keep_wall','x',47+s*4.5,6.25+.5*i,.5,1.5,3.6,.5,
                        voussoir_role='chamber_wedge',kran_ring=(s,i))
        c.run('inner_wall','x',47,12+4*s,4,-9,5.6,4)
        for u in (42,52):
            c.run('mural_tower','z',12+7.6*s,u,1.2,-9,18,1.6)
            c.slab('light_sill',u-1,u+1,11+7.6*s,13+7.6*s,18,18.4)
    c.slab('wall_walk',41,53,6,18,5.6,6,cutouts=[(45,49,10,14)],landing=True)
    for i in range(24):
        c.arch_head('keep_wall','x',47,6.25+.5*i,.5,6,17,.8,
                    voussoir_role='chamber_wedge',kran_ring=(0,i))
    for s in (-1,1):
        c.run('gate_tower','z',12,47+6.5*s,12,17,24,1)
        holes = Voids(17)
        holes.arch(0,2,17,20,.6,f'crown:{s}','gate_arch')
        c.run('gate_tower','x',47,12+6.5*s,14,17,24,1,holes,hoist=True)
    c.slab('tower_deck',39.6,54.4,4.6,19.4,24,24.5)
    c.battlement(39.6,54.4,4.6,19.4,24.5,1,1.2,.7)
    c.banner(47,12,24.5)
    windlass(c)
    # Three open bays let the lists pass beneath the stair.
    for a,b,n in [(22,33.8,3),(36,40,1)]:
        c.slab("bridge_bed",a,b,10.5,13.5,-.3,0,passage=a)
        holes = Voids(0)
        for i in range(n):
            holes.arch((i-(n-1)/2)*(b-a)/n,1.43,0,3.6,.44,f'span:{a}:{i}','gate_arch')
        c.run('gate_tower','x',(a+b)/2,12,b-a,0,5.6,3,holes,hoist=True)
        c.slab('wall_walk',a,b,10.5,13.5,5.6,6,span_floor=a)
    for i in range(25):
        x = 32-.4*i
        y = 6+.2*(i+1)
        if i:
            c.run('plinth','z',12,x-.2,3,6,y-.2,.4)
        for j in range(3):
            c.member('drum_step',x-.4,x,y-.2,y,10.5+j,11.5+j,lift_step=(i,j))
        for s in (-1,1):
            c.run('parapet','x',x-.2,12+1.3*s,.4,y,y+.9,.4)


def intact(parts):
    found = Counter()
    for p in parts:
        d = p.parameters
        for key in ('drive','lift_step'):
            if key in d:
                found[d[key]] += 1
        if d.get('keystone') and 'kran_ring' in d:
            found[d['kran_ring']] += 1
        if d.get('tackle') == (1,'lift'):
            found['link',d['link']] += 1
    want = Counter([('shaft',12),('drum',12),('lip',11),('lip',13)])
    want.update(('link',i) for i in range(148))
    want.update((s,i) for s in (-1,0,1) for i in range(24))
    want.update((i,j) for i in range(25) for j in range(3))
    for z in (8,16):
        want.update(('tread',z,i,0) for i in range(80))
        for s in (-.9,.9):
            want.update(('rim',z,i,s) for i in range(80))
            want.update(('spoke',z,i,s) for i in range(0,80,8))
    return want == found


def lanes():
    def lane(a,b,y,h=2):
        return Bounds((a,y,11.35),(b,y+h,12.65))
    yield lane(20.6,22,11)
    for i in range(25):
        yield lane(31.6-.4*i,32-.4*i,6+.2*(i+1))
    yield lane(32,45,6)
    yield lane(49,52,6)
    yield lane(48,64,-9,3)
    yield Bounds((45.2,-9,10.2),(47.5,9,13.8))
    yield Bounds((47.8,-9,10.2),(48.8,9,13.8))
    for x in (24,28,32,38):
        yield Bounds((x-.6,0,10.5),(x+.6,3,13.5))


def faults(boxes):
    local = [b for b in boxes if b.high[0]>20 and b.low[2]<14 and b.high[2]>10]
    for lane in lanes():
        near = [b for b in local if b.overlap(lane,0)>1e-5 and b.overlap(lane,2)>1e-5]
        if any(lane.intersects(b) for b in near) or not paved_below(lane,near):
            yield lane
