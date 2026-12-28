"""Norman foregate on the return road to the counterbank. Local field face Z=0."""
from collections import Counter
from .castleworks import portal
from .grammar import Bounds, paved_below
from .historic import Voids, hull


def guard(c, s):
    x = 7*s
    lights = Voids(0)
    for j in (-2, 0, 2):
        lights.rect(j, 1.4, .9, 1.6, f'bow:{s}:{j}')
        for side in (-1, 1):
            for k in range(4):
                points = [(x+j+side*u, .9+.4*h, z) for h in (k,k+1)
                          for z,w in ((0,.1),(2,.59)) for u in (w,.7)]
                c.mesh('portal_dress', hull(points), reveal=(s,j,side,k))
    c.run('gate_tower','x',x,1,10,0,3.5,2,lights)
    c.run('gate_tower','x',7.25*s,1,9.5,3.5,7.5,2)
    c.run('gate_tower','z',6,11.25*s,8,0,3.5,1.5)
    c.run('gate_tower','z',6,11.5*s,8,3.5,7.5,1)
    door = Voids(0)
    door.arch(0,.8,0,2.1,.3,f'guard:{s}','door_arch')
    c.run('gate_passage','z',6,2.75*s,8,0,3.5,1.5,door)
    c.run('gate_passage','z',6,2.75*s,8,3.5,7.5,.5)
    for i in range(16):
        c.arch_head('gate_tower','x',x,2.25+i*.5,.5,3.5,3.5,.5,fore_ring=(s,i))

    # A deep firebox recessed into the rear wall. Successive oversailing
    # cheeks narrow the smoke throat to the clear bore of the chimney.
    for side in (-1,1):
        c.run('gate_tower','x',x+3*side,11,4,0,3.5,2)
        width = 4 if side == s else 3.5
        c.run('gate_tower','x',x+(1+width/2)*side,11,width,3.5,7.5,2)
    c.run('inner_wall','x',x,11.75,2,0,7.5,.5)
    c.slab('plinth',x-1,x+1,9.4,11.5,0,.22)
    for side in (-1,1):
        c.stack('portal_dress',x+.86*side,.22,10.45,.28,2.1,1.4)
        for k in range(4):
            a,b = sorted((x+side*(.66-.12*k),x+side))
            c.member('corbel',a,b,1.62+.25*k,1.87+.25*k,10.5,11.5,throat=(s,side,k))
        c.run('inner_wall','z',11,x+.65*side,1,2.62,7.5,.7)
    for k in range(4):
        c.member('light_sill',x-1,x+1,1.62+.25*k,1.87+.25*k,9.4+.15*k,10,hood=(s,k))
    c.run('inner_wall','x',x,10.25,2,1.62,7.5,.5)
    c.run('inner_wall','x',x,11.25,.6,2.62,7.5,.5)
    for base,top,w in ((7.5,10.7,.65),(10.7,11,.85)):
        c.shell('pilaster',x-w,x+w,10.75-w,10.75+w,base,top,w-.3)


def foregate(c):
    start = len(c.placements)
    c.slab('plinth',-12,12,0,12,-.4,0)
    for s in (-1,1):
        guard(c,s)
    for i in range(16):
        c.arch_head('gate_passage','x',0,2.25+.5*i,.5,2,3.5,.5,fore_ring=(0,i))
    c.run('gate_tower','x',0,6,5,6,7.5,8)
    # The two end arches share their jambs with the flanking masonry.
    for z in (1,11):
        c.arch_head('gate_arch','x',0,z,2,2,3.5,.5,fore_ring=(0,15+z))
        c.run('gate_tower','x',0,z,5,6,7.5,2)
    portal(c,0,0,3.5,2,dogs=True)
    c.slab('wall_walk',-12,12,0,12,7.5,8,
           cutouts=[(x-.65,x+.65,10.1,11.4) for x in (-7,7)])
    for i in range(17):
        x = (i-8)*1.45
        for k in range(4):
            c.member('corbel',x-.24,x+.24,6.4+.4*k,6.8+.4*k,-.4*(k+1),0,bracket=(i,k))
        if i < 16:
            c.member('wall_walk',x+.24,x+1.21,7.6,8,-1.6,-1)
    c.battlement(-12,12,-1.6,12,8,.85,1,.6,faces='flr')
    for a,b in ((-11.55,3.2),(4.8,11.55)):
        c.run('parapet','x',(a+b)/2,11.775,b-a,8,8.85,.45)
        c.crenellate('merlon','x',a,b,11.775,8.85,.45)
    for i in range(40):
        z = 12+i*.32
        if i < 39:
            c.run('buttress','x',4,z+.16,1.6,0,7.8-i*.2,.32)
        c.member('stair',3.2,4.8,7.8-i*.2,8-i*.2,z,z+.32,fore_step=i)
    c.slab('bridge_bed',-2,2,12,31.2,-.35,0)
    c.slab('bridge_bed',-2,13,31.2,35.2,-.35,0)
    c.slab('bridge_bed',2,5,24.8,26.8,-.35,0)
    c.shift(start,-18,-88)


def intact(parts):
    tags = Counter()
    for p in parts:
        for k in ('fore_ring','bracket','fore_step','reveal','hood','throat'):
            if k in p.parameters and (k != 'fore_ring' or p.parameters.get('keystone')):
                tags[k] += 1
    return tags == dict(fore_ring=50,bracket=68,fore_step=40,reveal=48,hood=8,throat=16)


def lanes():
    yield -1,1,0,0,34
    yield 0,13,0,32.5,33.9
    yield -8,8,0,5.6,6.4
    yield -1,4.4,0,25,26
    for i in range(40):
        z = 12+.32*i
        yield 3.5,4.5,8-.2*i,z+.02,z+.30
    yield 3.5,4.5,8,.5,12
    yield -11,11,8,.5,1.5


def faults(boxes):
    boxes = [v for v in boxes if v.low[2] < -52 and v.low[0] < -5]

    def check(a,b,y,h,z,w,walk=False):
        lane = Bounds((a-18,y,z-88),(b-18,h,w-88))
        if any(lane.intersects(v) for v in boxes) or (walk and not paved_below(lane,boxes)):
            yield lane
    for a,b,y,z,w in lanes():
        yield from check(a,b,y,y+2,z,w,True)
    for x in (-7,7):
        yield from check(x-.2,x+.2,.4,11,10.6,10.9)
        for j in (-2,0,2):
            yield from check(x+j-.08,x+j+.08,1,2.4,0,2)
    for i in range(16):
        x = (i-7.5)*1.45
        yield from check(x-.25,x+.25,0,9,-.95,-.55)
