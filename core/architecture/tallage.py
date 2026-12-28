"""Tallage: a two-drop customs lock east of the Manchet oven court."""
from collections import Counter
import trimesh
from .grammar import Bounds, paved_below
from .historic import Voids
from .scarp import chain


def drop(c,x):
    # The oak lattice passes through a break in both barrel and chamber floor.
    for j in range(-7,8):
        z = .4*j
        c.member('portcullis',x-.14,x,.4,5.8,z-.07,z+.07,lock=(x,'pale',j))
    for j in range(10):
        y = .55+.56*j
        c.member('portcullis',x,x+.14,y,y+.16,-3,3,lock=(x,'rail',j))
    for s in (-1,1):
        chain(c,(x,5.75,s*2),(x,7.5,s*2),s,f'tallage{x}')
        for a in (-.35,.35):
            c.run('gate_guide','z',2.9*s,x+a,.2,-3,6,.3)
        c.run('gate_guide','z',3.35*s,x,.7,4,7.5,.8)
    for z,r,d in [(0,.21,7.4),(-2,.44,.8),(2,.44,.8),(-2.7,1.36,.15),(2.7,1.36,.15)]:
        m = trimesh.creation.cylinder(r,d,sections=48)
        c.mesh('bridge_pin',m.apply_translation((x,7.5,z)),lock=(x,'drive',z))


def tallage(c):
    start = len(c.placements)
    c.slab('bridge_bed',-1,33,-14,14,-3.45,-3,toll=True)
    for s in (-1,1):
        z = 7*s
        for u in (3.5,10.5):
            wall = Voids(-3)
            high = Voids(4)
            for i in range(6):
                a = (i-2.5)*5
                r = 1.74 if u==3.5 else .54
                wall.arch(a,r,-3 if u==3.5 else -1.7,.05,.45,f'toll:{s}:{u}:{i}','gate_arch')
                if u==10.5:
                    high.arch(a,1,4 if i==4 else 5,7.4,.36,f'clerk:{s}:{i}','window_arch')
            c.run('gate_tower','x',16,u*s,30,-3,3.6,1,wall)
            if u==10.5:
                c.run('gate_tower','x',16,u*s,30,4,10,1,high)
        for i in range(60):
            c.arch_head('keep_wall','z',z,1.25+i*.5,.5,3,.05,.55,
                        voussoir_role='chamber_wedge',toll_ring=(s,i))
        c.slab('wall_walk',1,31,z-4,z+4,3.6,4,clerk=s)
        for i in range(6):
            a = 3.5+5*i
            c.slab('light_sill',a-1.6,a+1.6,z+2*s-.52,z+2*s+.52,-3,-2.1)
            for j in range(3):
                c.member('chamber_board',a+j-1.4,a+j-.6,-2.1,-1.6,z+2*s-.4,z+2*s+.4)
        for i in range(35):
            a,y = 8+.4*i,-3+.2*(i+1)
            if i:
                c.run('plinth','z',12*s,a+.2,2,-3,y-.2,.4)
            c.member('drum_step',a,a+.4,y-.2,y,12*s-1,12*s+1,lock=(s,'rise',i))
            c.run('parapet','x',a+.2,13.25*s,.4,-3,y+1,.5)
        c.run('plinth','x',24,12*s,4,-3,3.6,2)
        c.slab('wall_walk',22,26,12*s-1,12*s+1,3.6,4,porch=s)
        c.run('parapet','x',24,13.25*s,4,-3,5,.5)
        c.run('gate_tower','z',12*s,26.5,3,-3,5,1)
    for i in range(60):
        if i in (7,8,51,52):
            continue
        x = 1.25+i*.5
        c.arch_head('keep_wall','z',0,x,.5,3,.05,.55,
                    voussoir_role='chamber_wedge',toll_ring=(0,i))
        c.slab('wall_walk',x-.25,x+.25,-3,3,3.6,4,bridge_row=i)
    for x in (5,27):
        drop(c,x)
        end = .5 if x==5 else 31.5
        gate = Voids(-3)
        gate.arch(0,2,-3,.5,.66,f'tallage:{x}','gate_arch')
        for j in range(-3,4):
            gate.arch(j*3,.67,5.5,8,.34,f'warden:{x}:{j}','window_arch')
        c.run('gate_tower','z',0,end,22,-3,10,1,gate)
        for s in (-1,1):
            u = end+(.5 if x==5 else -.5)
            c.run('mural_tower','x',u,12*s,2,-3,13,2)
            c.slab('tower_deck',u-1.25,u+1.25,12*s-1.25,12*s+1.25,13,13.4)
            c.battlement(u-1.25,u+1.25,12*s-1.25,12*s+1.25,13.4,.65,.8,.46)
            c.banner(u,12*s,13.4)
    # Transverse diaphragm arches bear short spans of the roof.
    for x in (2,9,16,23,30):
        for s in (-1,1):
            c.run('pilaster','x',x,s*3.5,1,4,7,1)
        for j in (-1,0,1):
            c.arch_head('keep_wall','z',7*j,x,1,3,7,.55,
                        voussoir_role='chamber_wedge',toll_ring=(x,'roof',j))
    for s in (-1,1):
        c.run('inner_wall','x',16,s*3.5,30,7,10.55,1)
        c.run('gate_tower','x',16,s*10.5,30,10,10.55,1)
    for x in (.5,31.5):
        c.run('gate_tower','z',0,x,22,10,10.55,1)
    c.slab('tower_deck',-.3,32.3,-11.3,11.3,10.55,11)
    c.battlement(-.3,32.3,-11.3,11.3,11,1,1.1,.72)
    c.shift(start,0,-205)


def keys(parts):
    for p in parts:
        d = p.parameters
        if 'lock' in d:
            yield d['lock']
        if 'toll_ring' in d and d.get('keystone'):
            yield d['toll_ring']
        if str(d.get('tackle',('', ''))[1]).startswith('tallage'):
            yield (*d['tackle'],d['link'])


def intact(parts):
    want = Counter((s,i) for s in (-1,0,1) for i in range(60)
                   if s or i not in (7,8,51,52))
    want.update((x,'roof',j) for x in (2,9,16,23,30) for j in (-1,0,1))
    want.update((s,'rise',i) for s in (-1,1) for i in range(35))
    for x in (5,27):
        want.update((s,f'tallage{x}',i) for s in (-1,1) for i in range(13))
        for kind,idx in [('pale',range(-7,8)),('rail',range(10)),('drive',(0,-2,2,-2.7,2.7))]:
            want.update((x,kind,i) for i in idx)
    return Counter(keys(parts)) == want


def lanes():
    def lane(a,b,z,w,y,h=2):
        return Bounds((a,y,z-w-205),(b,y+h,z+w-205))
    yield lane(-1,33,0,1.25,-3,3.2)
    yield lane(10,20,0,1,4)
    for s in (-1,1):
        yield lane(1,31,6*s,.8,-3)
        for i in range(6):
            yield lane(2.75+i*5,4.25+i*5,3*s,3,-3)
        for i in range(35):
            yield lane(8+i*.4,8.4+i*.4,12*s,.7,-2.8+.2*i)
        yield lane(22,25,12*s,.7,4)
        yield lane(22.95,24.05,9*s,3,4)
        yield lane(2,30,6*s,.8,4)
        for x in (7,25):
            yield lane(x-.45,x+.45,3*s,3,4)
    yield lane(6.5,25.5,0,.8,4)


def faults(boxes):
    local = [b for b in boxes if b.high[0]>-1 and b.low[2]<-191]
    for lane in lanes():
        near = [b for b in local if b.overlap(lane,0)>1e-5 and b.overlap(lane,2)>1e-5]
        if any(lane.intersects(b) for b in near) or not paved_below(lane,near):
            yield lane
