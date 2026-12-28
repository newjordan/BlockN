"""The reeve's solar: paired smoke and soil shafts in the west donjon wall."""
from collections import Counter

from .grammar import Bounds, paved_below
from .historic import Voids


def service_range(c):
    # Two independent drops: the upper seat is one bay farther north so
    # its chute passes behind solid masonry, never through the lower seat.
    c.slab('plinth', -17, -10, -4, 14, -.4, 0,
           cutouts=[(-16.6,-15.6,z-.5,z+.5) for z in (2,5)])
    for z in (2,5):
        c.shell('plinth', -17,-15.2,z-.9,z+.9,-3,-.4,.4)
        c.slab('plinth', -17,-15.2,z-.9,z+.9,-3.3,-3)
    rear = Voids(0)
    for z in (2,5):
        rear.arch(z-5,.44,1,2,.18,f'vent:{z}','window_arch')
    c.run('keep_wall','z',5,-16.8,18,0,21.6,.4,rear)
    for a,b in [(-4,1.2),(2.8,4.2),(5.8,7.2),(8.8,10.2),(11.8,14)]:
        c.run('keep_wall','z',(a+b)/2,-16.1,b-a,0,21.6,1)
    for n,base in enumerate((0,11)):
        seat, fire = 2+3*n, 8+3*n
        doors = Voids(base)
        for z in (seat,fire):
            doors.arch(z-5,.7,base,base+2.2,.25,f'reeve:{z}','door_arch')
        c.run('inner_wall','z',5,-15.3,18,base,base+7.9,.6,doors)
        c.run('inner_wall','z',5,-15.525,18,base+7.9,base+10.6,.15)
        for end in (-3.75,13.75):
            c.run('inner_wall','z',end,-15.225,.5,base+7.9,base+10.6,.45)
        for z in (2,5,8,11):
            if (z == 2 and n) or (z == 11 and not n):
                c.run('core_fill','z',z,-16.1,1.6,base,base+10.6,1)
        c.slab('light_sill',-16.6,-15,seat-.8,seat+.8,base+.36,base+.52,
               cutouts=[(-16.35,-15.85,seat-.26,seat+.26)], privy=n)
        for s in (-1,1):
            c.run('pilaster','x',-14.4,seat+s*.98,1.2,base,base+2.65,.3)
            c.run('portal_shaft','x',-14.8,fire+s*.9,.4,base,base+3.2,.35)
        c.slab('portal_shaft',-16.6,-14.4,fire-.8,fire+.8,base,base+.22,hearth=n)
        for j in range(5):
            c.slab('chamber_hood',-15,-14.1-.15*j,fire-1.2+.06*j,fire+1.2-.06*j,
                   base+3.2+.22*j,base+3.42+.22*j,solar_hood=(n,j))
        for end in (-3.75,13.75):
            lights = Voids(base)
            for k in (-1,0,1):
                lights.arch(1.22*k,.39,base+1,base+4.7-abs(k),.18,
                            f'solar:{end}:{base}:{k}','window_arch')
            c.run('keep_wall','x',-12.5,end,5,base,base+10.6,.5,lights)
        passage = Voids(base)
        passage.arch(-7.125,.64,base,base+2.2,.22,f'pass:{base}','door_arch')
        c.run('inner_wall','z',5,-10.25,17,base,base+7.9,.5,passage)
        c.run('inner_wall','z',5,-10.025,17,base+7.9,base+10.6,.05)
        for j in range(34):
            c.arch_head('inner_wall','x',-12.75,-3.25+.5*j,.5,2.25,base+7.9,.45,
                        voussoir_role='chamber_wedge',solar_ring=(n,j))
        holes = [(-16.6,-15.6,z-.8,z+.8) for z in ((5,8) if not n else (8,11))]
        c.slab('wall_walk',-17,-10,-4,14,base+10.6,base+11,cutouts=holes,solar_deck=n)
    c.battlement(-17,-10,-4,14,22,.9,1,.7,faces='fbl')
    for z in (8,11):
        c.shell('portal_shaft',-17,-15.2,z-1.2,z+1.2,22,27.25,.4)
        c.slab('light_sill',-17.2,-15,z-1.4,z+1.4,27.25,27.5,
                   cutouts=[(-16.6,-15.6,z-.8,z+.8)], solar_stack=z)


def intact(parts):
    for tag, expected in [('solar_hood',{(n,j) for n in range(2) for j in range(5)}),
                          ('privy',{0,1}), ('hearth',{0,1}), ('solar_stack',{8,11})]:
        if {p.parameters[tag] for p in parts if tag in p.parameters} != expected:
            return False
    return Counter(p.parameters['solar_ring'] for p in parts if 'solar_ring' in p.parameters
                   and p.parameters.get('keystone')) == Counter((n,j) for n in range(2) for j in range(34))


def routes():
    for y in (0,11,22):
        yield Bounds((-13,y,-2.52),(-8,y+2,-1.72))
        yield Bounds((-13,y,-2.52),(-12,y+2,13))
    for n in (0,1):
        y = 11*n
        for z in (2+3*n,8+3*n):
            yield Bounds((-14.3,y,z-.4),(-12,y+2,z+.4))


def faults(boxes):
    local = [b for b in boxes if b.low[0]<-7 and b.high[0]>-18 and b.low[2]<14 and b.high[2]>-4]
    for lane in routes():
        if not paved_below(lane,local) or any(lane.intersects(b) for b in local):
            yield lane
    for n in (0,1):
        for z,a,b in [(2+3*n,-3,11*n+.6),(8+3*n,11*n+.22,28)]:
            bore = Bounds((-16.3,a,z-.2),(-15.9,b,z+.2))
            if any(bore.intersects(box) for box in local):
                yield bore
