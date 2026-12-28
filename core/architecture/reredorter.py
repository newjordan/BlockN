"""Rainwright watergate: three vaulted ranges over a through-going mill leat."""
from collections import Counter

from .castle import Castle
from .grammar import Bounds, paved_below
from .historic import Voids
from .schema import BuildRequest


BAYS = range(-15, 16, 5)


def garderobe(c, x, level):
    y = level*6
    # The upper seats discharge behind the lower seats' backs, never through
    # a lower seat. Each bore ends at its own pierced capstone.
    c.run('keep_wall','x',x,8.5,5,y,y+5.6,1)
    c.run('inner_wall','x',x,6.85,5,y,y+.36,.3)
    c.run('inner_wall','x',x,7.9,5,y,y+.36,.2)
    for j in (-1,0,1):
        u = x+j
        active = j+1 >= level
        top = y+.36 if j+1 == level else y+5.6
        if active:
            for s in (-1,1):
                c.run('pilaster','x',u+s*.38,7.4,.24,y,top,.8)
        else:
            c.run('inner_wall','x',u,7.4,1,y,top,.8)
        if j+1 == level:
            for side in (-1,1):
                a,b = sorted((u+side*.18,u+side*.5))
                c.member('light_sill',a,b,top,y+.52,6.58,7.8,seat=(level,x,side))
            for a,b in ((6.58,7.18),(7.62,7.8)):
                c.member('light_sill',u-.18,u+.18,top,y+.52,a,b)
            c.run('inner_wall','x',u,7.9,1,y+.36,y+.52,.2)
            c.run('inner_wall','x',u,7.35,1,y+3.1,y+5.6,1.3)
        else:
            for z,d in ((6.85,.3),(7.9,.2)):
                c.run('inner_wall','x',u,z,1,y+.36,y+5.6,d)
    for s in (-1,1):
        c.run('keep_wall','x',x+s*2,7.35,1,y,y+5.6,1.3)
    # Privacy return, with the entrance handed away from the seat.
    s = 1 if level == 2 else -1
    c.run('inner_wall','x',x+s*.8,4,2.4,y,y+2.4,.4)
    c.run('light_sill','x',x+s*.8,4,2.4,y+2.4,y+2.6,.52)


def storey(c, level):
    y = level*6
    holes = [(x+j-.26,x+j+.26,7,7.8) for x in BAYS for j in range(level-1,2)]
    c.slab('tower_deck',-18,18,0,9,y-.4,y,cutouts=holes)
    for i in range(8):
        x = -17.5+i*5
        opening = Voids(y)
        if 0 < i < 7:
            opening.arch(-.85,.75,y,y+2.05,.25,f'cross:{level}:{i}','door_arch')
        else:
            opening.arch(-.85,.46,y+.9,y+2.2,.22,f'end:{level}:{i}','window_arch')
        c.run('keep_wall','z',3.85,x,5.7,y,y+3.1,1,opening)
        if i in (0,7):
            s = -1 if i == 0 else 1
            c.run('keep_wall','z',3.85,x+s*.25,5.7,y+3.1,y+5.6,.5)
    for x in BAYS:
        front = Voids(y)
        if x == (level-1)*10:
            front.arch(level-1,.84,y,y+2.3,.32,f'entry:{level}','door_arch')
        else:
            for s in (-1,1):
                front.arch(s*.72,.42,y+1,y+3.45,.23,f'light:{x}:{level}:{s}','window_arch')
        c.run('gate_tower','x',x,.5,5,y,y+5.6,1,front)
        for i in range(10):
            c.arch_head('keep_wall','x',x,1+(i+.5)*.57,.57,2,y+3.1,.5,
                        barrel=(level,x,i))
        garderobe(c,x,level)
    for s in (-1,1):
        for z,d in ((.5,1),(7.85,2.3)):
            c.run('keep_wall','z',z,s*17.75,d,y,y+5.6,.5)


def ascent(c):
    c.slab('bridge_bed',-18,18,-5,0,-.4,0)
    for level in (1,2):
        x,y = 11*(level-1),6*level
        c.run('buttress','x',x,-1.5,2,0,y-.35,3)
        c.slab('wall_walk',x-1,x+1,-3,0,y-.35,y)
        c.run('parapet','x',x,-2.85,2,y,y+.9,.3)
        for i in range(30):
            a = x-10+.3*i
            h = y-6+.2*(i+1)
            if h > .21:
                c.run('buttress','z',-1.5,a+.15,3,0,h-.2,.3)
            c.member('stair',a,a+.3,h-.2,h,-3,0,rise=(level,i))
            c.member('parapet',a,a+.3,h,h+.9,-3,-2.7)


def build_document():
    c = Castle(BuildRequest(product='norman-castle', detail='standard', seed=13,
                            parameters={'variation':0}))
    c.slab('bridge_bed',-24,24,6,9,-3.4,-3)
    for z in (6.5,8.5):
        c.run('plinth','x',0,z,48,-3,-.4,1)
    c.run('plinth','x',0,3,36,-3,-.4,6)
    for level in range(3):
        storey(c,level)
    c.slab('wall_walk',-18,18,0,9,17.6,18)
    c.battlement(-18,18,0,9,18,.9,1,.65)
    ascent(c)
    return c.document({'typology':'Rainwright reredorter','seats':21})


def intact(parts):
    keys = Counter(p.parameters['barrel'] for p in parts if 'barrel' in p.parameters
                   and p.parameters.get('keystone'))
    seats = Counter(p.parameters['seat'] for p in parts if 'seat' in p.parameters)
    return (keys == Counter((l,x,i) for l in range(3) for x in BAYS for i in range(10))
            and seats == Counter((l,x,s) for l in range(3) for x in BAYS for s in (-1,1)))


def routes():
    yield -24,24,-3,-.5,7.05,7.95
    for l in range(3):
        y,u = l*6,11*(l-1)
        yield u-.4,u+.4,y,y+2,-2.5,3.4
        yield -16.6,16.6,y,y+2,2.6,3.4
        for x in BAYS:
            a,b = x+(1.2 if l<2 else -1.2),x+l-1
            yield a-.4,a+.4,y,y+2,2.6,5.6
            yield min(a,b)-.4,max(a,b)+.4,y,y+2,4.8,5.6
            yield b-.4,b+.4,y,y+2,5,6.55
            yield b-.16,b+.16,-3,y+.52,7.2,7.6
        if l:
            for i in range(30):
                a,h = u-10+.3*i,y-6+.2*(i+1)
                yield a,a+.3,h,h+2,-2.5,-.5


def faults(boxes):
    for a,b,y,h,z,w in routes():
        lane = Bounds((a,y,z),(b,h,w))
        local = [v for v in boxes if v.high[0] > a and v.low[0] < b
                 and v.high[2] > z and v.low[2] < w]
        if not paved_below(lane,local) or any(lane.intersects(v) for v in local):
            yield lane
