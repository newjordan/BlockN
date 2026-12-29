"""Felsenwerk: a level powder street beneath three climbing gun platforms."""
import trimesh

from .backburg import Z
from .grammar import Bounds, paved_below
from .historic import Voids
from .scarp import chain

TIERS = ((326,8), (342,12), (358,16))


def tackle(c,x,h):
    # Two independent falls share a through axle. Opposite runs carry stone weights.
    for z in (-6,-4):
        c.mesh('bridge_pin',trimesh.creation.cylinder(1.18,.32,sections=48).apply_translation(
            (x,h+3.6,z)), gear=(x,z,'sheave'))
        for s,y in [(-1,1.6),(1,h+1.6)]:
            u = x+s*1.25
            start = len(c.placements)
            chain(c,(u,y,z),(u,h+3.6,z),s,'fall')
            for p in c.placements[start:]:
                p.parameters.pop('tackle')
                p.parameters['gear'] = (x,z,s,p.parameters.pop('link'))
            if s>0:
                c.member('light_sill',u-.46,u+.46,y-1.6,y,z-.44,z+.44,gear=(x,z,'weight'))
            else:
                c.member('bridge_pin',u-.06,u+.06,.14,y,z-.06,z+.06,gear=(x,z,'hanger'))
    c.mesh('bridge_pin',trimesh.creation.cylinder(.22,6,sections=24).apply_translation(
        (x,h+3.6,-5)),gear=(x,'axle'))
    c.member('chamber_board',x-2.3,x-.2,0,.16,-6.4,-3.6,gear=(x,'cage'))
    for j in (-1,0,1):
        for k in (-1,0,1):
            shot = trimesh.creation.icosphere(subdivisions=2,radius=.28)
            c.mesh('bridge_pin',shot.apply_translation((x-1.25+.58*j,.44,-5+.58*k)),gear=(x,j,k,'shot'))
    for z in (-7.8,-2.2):
        holes = Voids(0)
        for y in (0,h):
            holes.arch(-1.25,1,y,y+2.05,.32,f'cage:{x}:{z}:{y}','gate_arch')
        c.run('gate_tower','x',x,z,6,0,h+5,.6,holes,battery=True)
    for s in (-1,1):
        c.run('gate_tower','z',-5,x+2.7*s,5,0,h+5,.6)
    c.slab('tower_deck',x-3.4,x+3.4,-8.4,-1.6,h+5,h+5.4)
    c.battlement(x-3.4,x+3.4,-8.4,-1.6,h+5.4,.7,.9,.5)
    c.banner(x,-5,h+5.4)


def terrace(c,x,h):
    for z in (2,10):
        holes = Voids(0)
        for i in (-5,0,5):
            holes.arch(i,1.2 if z==2 else .48,0 if z==2 else 1,1.9,.4,
                       f'store:{x}:{z}:{i}','gate_arch')
        c.run('keep_wall','x',x,z,16,0,h-4.5,1,holes,battery=True)
    for j in range(32):
        c.arch_head('inner_wall','z',6,x-7.75+.5*j,.5,3.5,h-4.5,.5,
                    voussoir_role='chamber_wedge',casemate=(x,j))
    for dx in (-7.5,7.5):
        wall = Voids(0)
        wall.arch(0,1.17,0,2.6,.4,f'road:{x}:{dx}','gate_arch')
        c.run('gate_tower','z',0,x+dx,21,0,h-.5,1,wall,battery=True)
    for dx in (-5,5):
        c.run('buttress','z',-6,x+dx,9,0,h-.5,1)
        c.run('buttress','z',11,x+dx,2,-10,h,1.4)
        for z in (4,6,8):
            c.drum('chamber_board',x+dx-1.4,z,0,1.25,.55)
            for y in (.16,.92):
                c.drum('bridge_pin',x+dx-1.4,z,y,y+.1,.58)
    for dx in (-5,5):
        c.arch_head('inner_wall','z',0,x+dx,1,1.5,h-2.5,.5,
                    voussoir_role='chamber_wedge',casemate=('road',x,dx))
    c.slab('wall_walk',x-8,x+8,-10.5,10.5,h-.5,h,
           cutouts=[(x-3,x+3,-8.1,-1.9)],battery_floor=x)
    tackle(c,x,h)
    # The last barbican has a bombproof barrel over the firing line.
    ports = Voids(h)
    for i in (-5,0,5):
        ports.arch(i,.91,h+.68,h+1.8,.34,f'port:{x}:{i}','gate_arch')
        for s in (-1,1):
            u = x+i+s*.53
            c.member('chamber_board',u-.12,u+.12,h+.28,h+1.32,5,8.6)
            for z in (5.6,8):
                wheel = trimesh.creation.cylinder(.49,.25,sections=24)
                wheel.apply_transform(trimesh.transformations.rotation_matrix(1.570796327,[0,1,0]))
                c.mesh('chamber_board',wheel.apply_translation((u+s*.24,h+.49,z)))
        for z,r,l in [(8,.44,6.8),(11.25,.54,.3),(5,.54,.48),(7,.48,.22)]:
            tube = trimesh.creation.annulus(.31,r,height=l,sections=32)
            c.mesh('bridge_pin',tube.apply_translation((x+i,h+1.45,z)),gear=(x,i,'tube',z))
    covered = x==358
    c.run('curtain_wall','x',x,10,16,h,h+(4 if covered else 3.1),1,ports,battery=True)
    if covered:
        rear = Voids(h)
        for i in (-5,0,5):
            rear.arch(i,1.25,h,h+2.3,.4,f'rear:{i}','gate_arch')
        c.run('keep_wall','x',x,2,16,h,h+4,1,rear,battery=True)
        for j in range(32):
            c.arch_head('inner_wall','z',6,x-7.75+.5*j,.5,3.5,h+4,.5,
                        voussoir_role='chamber_wedge',casemate=('roof',j))
        c.slab('tower_deck',350,366,2,10,h+8,h+8.4)
        c.battlement(350,366,2,10,h+8.4,1,1,.6)
    else:
        c.crenellate('merlon','x',x-8,x+8,10,h+3.1,1)
    for side in (-1,1):
        c.run('parapet','z',0,x+7.7*side,19,h,h+1,.6)


def felsenwerk(c):
    start = len(c.placements)
    c.slab('bridge_bed',298,306,-2,2,-.5,0,battery_floor='link')
    for z in (-1.7,1.7):
        c.run('parapet','x',302,z,8,0,1,.6)
        c.run('plinth','x',302,z,8,-10,-.5,.6)
    c.slab('bridge_bed',306,318,-14.5,2,-.5,0,battery_floor='turn')
    c.slab('bridge_bed',318,366,-10.5,10.5,-.5,0,battery_floor='street')
    for u in range(307,366,2):
        c.run('plinth','z',-6.25 if u<318 else 0,u,16.5 if u<318 else 21,-10,-.5,1)
    for z in (-10,10):
        c.run('curtain_wall','x',342,z,48,-10,-.5,1)
    for x,h in TIERS:
        terrace(c,x,h)
        n = 40 if h==8 else 20
        for j in range(n):
            u,y = x-.4*(n-j),h-.2*(n-j-1)
            c.run('plinth','z',-12.5,u+.2,4,-10,y-.2,.4)
            c.member('drum_step',u,u+.4,y-.2,y,-14.5,-10.5,gear=('rise',x,j))
            for z in (-14.2,-10.8):
                c.member('parapet',u,u+.4,y,y+1,z-.3,z+.3)
        c.run('gate_tower','x',x+4,-12.5,8,-10,h-.5,4)
        c.slab('wall_walk',x,x+8,-14.5,-10.5,h-.5,h,battery_floor=-x)
        c.run('parapet','x',x+4,-14.2,8,h,h+1,.6)
    c.shift(start,0,Z)


def keys(parts):
    for p in parts:
        d = p.parameters
        if 'gear' in d:
            yield d['gear']
        if d.get('keystone'):
            if d.get('battery'):
                yield d['opening_id']
            if 'casemate' in d:
                yield d['casemate']


def lanes():
    def lane(a,b,l,r,h=0):
        return Bounds((a,h,Z+l),(b,h+2,Z+r))
    yield lane(298,366,-.8,.8)
    yield lane(307,309,-13,0)
    yield lane(308,310,-13,-12)
    for x,h in TIERS:
        yield lane(x-6,x+6,2.7,3.3)
        for i in (-5,0,5):
            yield lane(x+i-.65,x+i+.65,0,8.9)
            yield lane(x+i-.65,x+i+.65,0,4.6,h)
        for y in (0,h):
            yield lane(x-1.9,x-.6,-1.9,0,y)
        yield lane(x-6,x+6,-.8,.8,h)
        yield lane(x+3.3,x+4.4,-12.5,0,h)
        yield lane(x,x+8,-13,-12,h)
        for j in range(40 if h==8 else 20):
            yield lane(x-.4*(j+1),x-.4*j,-13,-12,h-.2*j)


def faults(boxes):
    local = [b for b in boxes if b.high[0]>298 and b.high[1]>=-1e-5]
    for lane in lanes():
        nearby = [b for b in local if b.low[1]<lane.high[1] and b.high[1]>=lane.low[1]-1e-5
                  and b.low[0]<lane.high[0] and b.high[0]>lane.low[0]]
        if any(lane.intersects(b) for b in nearby) or not paved_below(lane,nearby):
            yield lane
