"""The Manchet: flour and bread traffic on separate levels beyond the Courser."""
from collections import Counter

from .grammar import Bounds, paved_below
from .historic import Voids, oriented_profile


OVENS = (-12,-4,4,12)


def oven(c,x):
    # Long peel through the narrow mouth, broad baking sole, then a
    # second, higher opening into the base of the chimney.
    c.slab('plinth',x-2,x+2,-55,-48.5,-3,-2.1,sole=x)
    mouth = Voids(-2.1)
    mouth.arch(0,.77,-2.1,-1.55,.29,f'peel:{x}','door_arch')
    c.run('inner_wall','x',x,-49,4,-2.1,.6,1,mouth,bake_key=(x,'mouth'))
    for s in (-1,1):
        c.run('inner_wall','z',-51.5,x+s*1.7,4,-2.1,-1.4,.6)
    for j in range(8):
        c.arch_head('inner_wall','x',x,-49.75-.5*j,.5,1.4,-1.4,.6,
                    voussoir_role='chamber_wedge',bake_key=(x,j))
    throat = Voids(-2.1)
    throat.arch(0,.48,-1.48,-.68,.22,f'draw:{x}','window_arch')
    c.run('inner_wall','x',x,-53.75,4,-2.1,.6,.5,throat,bake_key=(x,'draw'))
    c.run('inner_wall','x',x,-54.8,4,-2.1,.6,.4)
    for s in (-1,1):
        c.run('inner_wall','x',x+1.25*s,-54.3,1.5,-2.1,.6,.6)
    for j,(r,y,t) in enumerate([(1.25,.6,1),(1.1,1,1.4),(.96,1.4,8),
                                (1.12,8,8.4),(.96,8.4,9),(1.19,9,9.4)]):
        c.shell('gate_tower',x-r,x+r,-54.3-r+.2,-54.3+r-.2,y,t,r-.5,chimney=(x,j))


def granary(c,x):
    for s in (-1,1):
        wall = Voids(-3)
        arcade = Voids(4)
        for j in range(8):
            z = (j-3.5)*4
            wall.arch(z,.45,-1.45,-.35,.2,f'vent:{x}:{s}:{j}','window_arch')
            arcade.arch(z,1.48,4,6.9,.37,f'dole:{x}:{s}:{j}','gate_arch')
            # Stone counters at the open bays, raised bins below.
            c.slab('light_sill',x+3.35*s-.6,x+3.35*s+.6,z-24,z-21,4,4.9,counter=(x,s,j))
            u = x+2.23*s
            c.shell('plinth',u-.68,u+.68,z-24,z-21,-3,-1.92,.22)
        c.run('keep_wall','z',-22.5,x+3.5*s,33,-3,0,1,wall)
        c.run('keep_wall','z',-22.5,x+3.5*s,33,4,9,1,arcade)
        c.roof_plane('tower_roof',[(x+4.55*s,8.9,-40),(x+4.55*s,8.9,-5),
                                  (x,13,-5),(x,13,-40)],rafter='roof_rafter')
    for j in range(33):
        c.arch_head('inner_wall','x',x,-6.5-j,1,3,0,.6,
                    voussoir_role='chamber_wedge',flour_key=(x,j))
    c.slab('wall_walk',x-4,x+4,-39,-6,3.6,4,dole=x)
    for s in (-1,1):
        c.run('keep_wall','z',-22.5,x+3.8*s,33,0,3.6,.4)
    for z,base in ((-5.5,-3),(-39.5,4)):
        end = Voids(base)
        if base < 0:
            end.arch(0,1.35,-3,0,.4,f'sack:{x}','gate_arch')
            for k in (-2,0,2):
                end.arch(k,.66,5,7,.24,f'loaf:{x}:{k}','window_arch')
        else:
            end.arch(0,1.35,4,7,.4,f'issue:{x}','gate_arch')
        c.run('keep_wall','x',x,z,8,base,9,1,end)
        c.profile_wall('keep_wall',[(x-4,9),(x+4,9),(x,12.95)],'x',z,1)


def bakehouse(c):
    start = len(c.placements)
    c.slab('bridge_bed',-17,17,-56,0,-3.45,-3,cutouts=[(-2,2,-39,-4)])
    for x in OVENS:
        oven(c,x)
    for x in (-11,11):
        granary(c,x)
    # A cart road from the posterns, with a level apron above four tunnels.
    for j in range(35):
        y = -3+.2*j
        if j:
            c.run('plinth','x',0,-4.5-j,4,-3.45,y-.4,1)
        for k in range(4):
            profile = [(-1,y-.4),(0,y-.4),(0,y),(-1,y+.2)]
            c.mesh('stair',oriented_profile(profile,1,'z',-4-j,k-1.5),cart=(j,k))
        for x in (-2.3,2.3):
            c.run('parapet','z',-4.5-j,x,1,-3,y+1.1,.6)
    for j in range(5):
        openings = Voids(-3)
        for x in (-11,-4.5,4.5,11):
            openings.arch(x,2,-3,.65,.5,f'cart:{x}:{j}','gate_arch')
        c.run('gate_tower','x',0,-39.5-j,30,-3,3.6,1,openings,apron=True)
    c.slab('wall_walk',-15,15,-44,-39,3.6,4,turning=True)
    c.battlement(-15,15,-44,-39,4,.8,.9,.6,faces='flr')
    c.shift(start,-18,-159)


def intact(parts):
    seen = Counter()
    for p in parts:
        d = p.parameters
        if d.get('keystone'):
            for tag in ('flour_key','bake_key','apron'):
                if tag in d:
                    seen[tag,d['opening_id'] if tag=='apron' else d[tag]] += 1
        if 'cart' in d:
            seen['cart',d['cart']] += 1
    expected = {('cart',(j,k)) for j in range(35) for k in range(4)}
    expected.update(('flour_key',(x,j)) for x in (-11,11) for j in range(33))
    expected.update(('bake_key',(x,j)) for x in OVENS for j in (*range(8),'mouth','draw'))
    expected.update(('apron',f'cart:{x}:{j}') for x in (-11,-4.5,4.5,11) for j in range(5))
    return seen == Counter(expected)


def routes():
    def lane(x,w,a,b,y,h=2.5):
        return Bounds((x-w-18,y,-159-b),(x+w-18,y+h,-159-a))
    yield lane(0,12,1,3,-3)
    yield lane(0,1.3,2,4,-3)
    for j in range(35):
        yield lane(0,1.3,4+j,5+j,-3+.2*(j+1))
    yield lane(0,12,40,43,4)
    yield lane(0,1.3,39,41,4)
    for x in (-11,11):
        yield lane(x,1,0,46,-3)
        yield lane(x,1,6,42,4)
    yield lane(0,13,45,47,-3)
    for x in OVENS:
        yield lane(x,.65,46,48.5,-3)
        yield lane(x,.43,48.5,53.5,-2.1,.7)
        yield lane(x,.27,50,54.45,-1.34,.58), False
        yield lane(x,.27,54.1,54.5,-1,11), False


def faults(boxes):
    yard = [b for b in boxes if b.low[2] < -159]
    for item in routes():
        lane, floor = item if isinstance(item,tuple) else (item,True)
        near = [b for b in yard if b.overlap(lane,2)>1e-5 and b.overlap(lane,0)>1e-5]
        if (floor and not paved_below(lane,near)) or any(lane.intersects(b) for b in near):
            yield lane
