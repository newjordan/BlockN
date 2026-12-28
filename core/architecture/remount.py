"""The Courser: low horse courts and a high fodder road beyond the Spur."""
from collections import Counter

from .grammar import Bounds, paved_below
from .historic import Voids, oriented_profile


def stable(c, x):
    # Three parallel barrels share the two open stall walls. Each horse
    # has its own stone trough, with a low partition between neighbours.
    for side in (-1, 1):
        arcade, lights = Voids(-3), Voids(-3)
        for j in range(8):
            z = -10.5-3*j
            arcade.arch(z+21, 1.09, -3, -.45, .3, f'stall:{x}:{side}:{j}', 'door_arch')
            lights.arch(z+21, .53, -1.4, .6, .2, f'air:{x}:{side}:{j}', 'window_arch')
            lights.arch(z+21, .68, 4.7, 6.2, .22, f'hay:{x}:{side}:{j}', 'window_arch')
            u = x+4.95*side
            c.member('plinth', u-.45,u+.45,-3,-2.45,z-1,z+1, manger=(x,side,j))
            c.shell('light_sill', u-.45,u+.45,z-1,z+1,-2.45,-2.1,.14)
            if j:
                c.run('pilaster','x',x+3.85*side,z+1.5,3,-3,-1.65,.26)
        c.run('inner_wall','z',-21,x+2*side,24,-3,1.6,.8,arcade, stall_wall=True)
        c.run('keep_wall','z',-21,x+6*side,24,-3,7.6,.8,lights)
        for j in range(9):
            c.run('buttress','x',x+6.78*side,-9-3*j,.76,-3,3.6,.82)
            c.run('buttress','x',x+6.6*side,-9-3*j,.4,3.6,7.6,.65)
        c.roof_plane('tower_roof',[(x+side*6.95,7.42,-34.4),(x+side*6.95,7.42,-7.6),
                                  (x,12.6,-7.6),(x,12.6,-34.4)], rafter='roof_rafter')
    for z in (-8.5,-33.5):
        end = Voids(-3)
        end.arch(0,1.45,-3,.15,.35,f'horse:{x}:{z}','gate_arch')
        if z == -33.5:
            end.arch(0,1.45,4,6.6,.35,f'loft:{x}','gate_arch')
        for k in (-4,0,4):
            if k or z == -8.5:
                end.arch(k,.75,4.75,6.4,.27,f'loft:{x}:{z}:{k}','window_arch')
        c.run('keep_wall','x',x,z,12.8,-3,8.5,1,end)
        c.profile_wall('keep_wall',[(x-5.35,8.5),(x+5.35,8.5),(x,12.45)],'x',z,1)
    for k in (-4,0,4):
        for j in range(24):
            c.arch_head('inner_wall','x',x+k,-9.5-j,1,1.6,1.6,.4,
                        voussoir_role='chamber_wedge', stable_ring=(x,k,j))
    c.slab('wall_walk',x-5.6,x+5.6,-33,-9,3.6,4,hay_floor=x)


def remount(c):
    start = len(c.placements)
    c.slab('bridge_bed',-18,18,-39,0,-3.45,-3)
    for x in (-11,11):
        stable(c,x)
    # Continue the bascule road above the two postern yards. A through
    # arch beneath the ramp lets riders change sides without climbing.
    for j in range(4):
        c.arch_head('gate_passage','z',-18,j-1.5,1,1.6,-.6,.4,road_arch=j)
    for z in (-16.2,-19.8):
        c.run('gate_passage','x',0,z,4,-3,-.6,.4)
    for j in range(34):
        y, top = 4*j/34, 4*(j+1)/34
        base = 1.4 if 16 <= j < 20 else -3
        c.run('plinth','x',0,-j-.5,4,base,y-.4,1)
        for x in (-2,2):
            c.run('parapet','z',-j-.5,x,1,y,top+.95,.8)
        for k in range(4):
            profile = [(-1,y-.4),(0,y-.4),(0,y),(-1,top)]
            c.mesh('stair',oriented_profile(profile,1,'z',-j,k-1.5),hay_road=(j,k))
    through = Voids(-3)
    for x in (-11,11):
        through.arch(x,1.45,-3,.15,.35,f'pass:{x}','gate_arch')
    c.run('gate_tower','x',0,-36,36,-3,3.6,4,through)
    c.slab('wall_walk',-18,18,-38,-34,3.6,4,hay_turn=True)
    c.battlement(-18,18,-38,-34,4,.8,.9,.6,faces='flr')
    c.shift(start,-18,-120)


def intact(parts):
    keys = Counter()
    for p in parts:
        data = p.parameters
        for tag in ('stable_ring','road_arch','stall_wall','manger','hay_road'):
            if tag in data and (tag in ('manger','hay_road') or data.get('keystone')):
                keys[tag, data['opening_id'] if tag == 'stall_wall' else data[tag]] += 1
    expected = {('road_arch',i) for i in range(4)}
    expected.update(('hay_road',(i,k)) for i in range(34) for k in range(4))
    for x in (-11,11):
        expected.update(('stable_ring',(x,k,j)) for k in (-4,0,4) for j in range(24))
        for s in (-1,1):
            for j in range(8):
                expected.add(('manger',(x,s,j)))
                expected.add(('stall_wall',f'stall:{x}:{s}:{j}'))
    return keys == Counter(expected)


def routes():
    def lane(a,b,y,d,e,h=2.8):
        return Bounds((a-18,y,-120-e),(b-18,y+h,-120-d))
    for j in range(34):
        yield lane(-1.35,1.35,4*(j+1)/34,j,j+1)
    yield lane(-12,12,4,34,37)
    yield lane(-3.6,3.6,-3,17.5,18.5,2.2)
    for s in (-1,1):
        x = s*11
        yield lane(x-1,x+1,4,10,37)
        yield lane(x-1,x+1,-3,4,39)
        yield lane(5.5*s-1,5.5*s+1,-3,0,6)
        yield lane(*sorted((3*s,12*s)),-3,4,6)
        yield lane(3.1*s-.55,3.1*s+.55,-3,5,19,2.2)
        for j in range(8):
            yield lane(x-4,x+4,-3,10+3*j,11+3*j,2.4)


def faults(boxes):
    yard = [b for b in boxes if b.low[2] < -120 and b.low[1] < 7]
    for lane in routes():
        near = [b for b in yard if b.overlap(lane,2)>1e-5 and b.overlap(lane,0)>1e-5]
        if not paved_below(lane,near) or any(lane.intersects(b) for b in near):
            yield lane
