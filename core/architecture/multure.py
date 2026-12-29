"""Multure: the siege reserve east of Tallage. Local z=0 is the cart road."""
from collections import Counter

import trimesh

from .grammar import Bounds, paved_below
from .historic import Voids, oriented_profile


def crossing(c):
    for x in (34,44,54,64):
        c.run('plinth','x',x,0,2,-14,-3.6,8)
        if x in (44,54):
            for s in (-1,1):
                z = 6*s
                c.ring('mural_tower',x,z,2.5,1,-14,5)
                c.ring('parapet',x,z,2.8,.55,5,6)
                c.slab('tower_deck',x-1.55,x+1.55,z-1.55,z+1.55,4.6,5)
                for j in range(10):
                    c.ring('merlon',x,z,2.8,.55,6,7,arc=(.628*j,.628*j+.36))
                c.banner(x,z,5)
    for x in (39,49,59):
        for j in range(8):
            c.arch_head('keep_wall','x',x,j-3.5,1,4,-8.4,.8,
                        voussoir_role='chamber_wedge',grain_arch=(x,j))
    c.slab('bridge_bed',33,65,-4,4,-3.6,-3,grain_floor='span')
    for s in (-1,1):
        for a,b in ((33,42),(46,52),(56,65)):
            c.run('parapet','x',(a+b)/2,3.5*s,b-a,-3,-1.6,1)
            c.crenellate('merlon','x',a,b,3.5*s,-1.6,.8)
    for i in range(30):
        x,y = 65.5+i,-3+i/10
        c.run('plinth','x',x,0,1,-6,y-.5,10)
        for j in range(8):
            c.mesh('stair',oriented_profile([(-.5,y-.5),(.5,y-.5),(.5,y+.1),(-.5,y)],
                                            1,'x',x,j-3.5),grain_ramp=(i,j))
        for s in (-1,1):
            c.run('parapet','x',x,4.5*s,1,y-.5,y+1.1,1)


def reserve(c,s):
    for k in range(3):
        d,y = 10+7*k,2*k
        z = (d+3.5)*s
        c.run('plinth','z',z,107,7,-3,y-.4,24)
        c.slab('wall_walk',95,119,z-3.5,z+3.5,y-.4,y,grain_floor=(s,k))
        for side in (-1,1):
            x = 107+11.5*side
            c.run('gate_tower','z',z,x,7,y,y+5,1)
            c.crenellate('merlon','z',z-3.5,z+3.5,x,y+5,.8)
        for j in (-3,-2,-1,1,2,3):
            x,b = 107+3*j+.65*(1 if j>0 else -1),(d+4.5)*s
            c.shell('inner_wall',x-1.42,x+1.42,b-2.35,b+2.35,y,y+2,.32)
            c.slab('light_sill',x-1.1,x+1.1,b-2.03,b+2.03,y,y+1.55,grain_bin=(s,k,j))
        for i in range(10):
            b,h = (d+2.25+.5*i)*s,y+.2*i
            if i:
                c.run('plinth','x',107,b,4,y,h,.5)
            c.member('drum_step',105,109,h,h+.2,b-.25,b+.25,grain_step=(s,k,i))
    c.run('plinth','z',33*s,107,4,-3,5.6,24)
    c.slab('wall_walk',95,119,33*s-2,33*s+2,5.6,6,grain_floor=(s,3))
    c.run('parapet','x',107,34.5*s,24,6,7,1)
    c.crenellate('merlon','x',95,119,34.5*s,7,.8)
    for x in (95.5,118.5):
        c.run('parapet','z',33*s,x,4,6,7,1)


def mill(c):
    c.run('plinth','x',107,0,24,-3,-.4,20)
    c.slab('wall_walk',95,119,-10,10,-.4,0,grain_floor='mill')
    for x in (95.5,118.5):
        wall = Voids(0)
        wall.arch(0,2.5,0,4,.6,f'cart:{x}','gate_arch')
        for j in range(-2,3):
            wall.arch(3*j,1,7,9,.4,f'light:{x}:{j}','window_arch')
        c.run('gate_tower','z',0,x,20,0,16,1,wall,grain_wall=True)
    for s in (-1,1):
        wall = Voids(0)
        for j in range(-2,3):
            wall.arch(4.25*j,1.65,0,3.5,.42,f'store:{s}:{j}','gate_arch')
        c.run('keep_wall','x',107,9.5*s,22,0,16,1,wall,grain_wall=True)
        reserve(c,s)
    for j in range(22):
        c.arch_head('keep_wall','z',0,96.5+j,1,9,6,1,
                    voussoir_role='chamber_wedge',grain_arch=('mill',j))
    c.slab('tower_deck',95,119,-10,10,16,16.4)
    c.battlement(95,119,-10,10,16.4,1,1,.7)
    # Two edge runners share a radial spindle; the long ends take the traces.
    c.ring('plinth',107,0,3.5,1.8,0,.45)
    def cylinder(role,name,r,a,b):
        c.mesh(role,trimesh.creation.cylinder(r,segment=(a,b),sections=48),horse_mill=name)
    cylinder('bridge_pin','pivot',.3,(107,0,0),(107,3,0))
    cylinder('bridge_leaf','sweep',.16,(100,1.75,0),(114,1.75,0))
    for s in (-1,1):
        cylinder('chamber_wedge',('runner',s),1.3,(107+2*s,1.75,0),(107+3.2*s,1.75,0))
        cylinder('bridge_pin',('yoke',s),.13,(107+6*s,1.75,-1),(107+6*s,1.75,1))


def multure(c):
    start = len(c.placements)
    crossing(c)
    mill(c)
    c.shift(start,0,-205)


def keys(parts):
    for p in parts:
        d = p.parameters
        if d.get('keystone'):
            if 'grain_arch' in d:
                yield d['grain_arch']
            if d.get('grain_wall'):
                yield d['opening_id']
        for tag in ('horse_mill','grain_ramp','grain_step'):
            if tag in d:
                yield (tag,d[tag])


def intact(parts):
    want = Counter((x,j) for x in (39,49,59) for j in range(8))
    want.update(('mill',j) for j in range(22))
    for x in (95.5,118.5):
        want[f'cart:{x}'] += 1
        want.update(f'light:{x}:{j}' for j in range(-2,3))
    want.update(('grain_ramp',(i,j)) for i in range(30) for j in range(8))
    want.update(('horse_mill',k) for k in ('pivot','sweep'))
    for s in (-1,1):
        want.update(f'store:{s}:{j}' for j in range(-2,3))
        want.update(('horse_mill',(k,s)) for k in ('runner','yoke'))
        want.update(('grain_step',(s,k,i)) for k in range(3) for i in range(10))
    return Counter(keys(parts)) == want


def lanes():
    def lane(a,b,y,z,w):
        return Bounds((a,y,z-w-205),(b,y+3,z+w-205))
    yield lane(33,65,-3,0,1.5)
    for i in range(30):
        yield lane(65+i,66+i,-2.9+i/10,0,1.5)
    yield lane(95,99,0,0,1.5)
    yield lane(98,99,0,0,7)
    for s in (-1,1):
        yield lane(98,116,0,s*7,1)
        yield lane(106,108,0,s*9,2)
        for k in range(4):
            yield lane(97,117,2*k,(11+7*k)*s,.8)
            if k<3:
                for i in range(10):
                    yield lane(106,108,2*k+.2*(i+1),(12.25+7*k+i*.5)*s,.25)


def faults(boxes):
    yard = [b for b in boxes if b.high[0]>33 and b.low[2]<-169]
    for lane in lanes():
        near = [b for b in yard if b.overlap(lane,0)>1e-5 and b.overlap(lane,2)>1e-5]
        if any(lane.intersects(b) for b in near) or not paved_below(lane,near):
            yield lane
