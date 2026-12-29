"""Flutburg: three independently gated flood arches east of the powder street."""
import trimesh

from .backburg import Z
from .grammar import Bounds, paved_below
from .historic import Voids
from .scarp import chain

STAGES = [(366+24*i,2.4*i) for i in range(3)]


def weir(c,a,h):
    x = a+6
    for j in range(16):
        z = 14-2*j
        y = -7-.32*j
        c.run("plinth","x",x,z-1,6,-13,y-.65,2)
        c.slab('bridge_bed',x-3,x+3,z-2,z,y-.65,y,spill=(a,j))
        for s in (-1,1):
            c.run('buttress','z',z-1,x+s*3.5,2,y-.65,y+1.1,1)
    # Full barrel between the two scour walls, each order bears on both banks.
    for s in (-1,1):
        c.run('plinth','z',0,x+s*5,6,-11,h-5.2,2)
        c.run("plinth","z",0,x+s*5.3,6,h-5.2,h-.6,1.4)
    for j in range(12):
        c.arch_head('inner_wall','x',x,-2.75+.5*j,.5,4,h-5.2,.6,
                    voussoir_role='chamber_wedge',flood=(a,j))
        y = h+.2*(j+1)
        c.run('bridge_bed','z',0,a+j+.5,6,h-.6,y-.2,1)
        c.member('drum_step',a+j,a+j+1,y-.2,y,-3,3,flood_step=(a,'road',j))
        for z in (-2.7,2.7):
            c.run('parapet','z',z,a+j+.5,.6,y,y+1,1)
            if j%2:
                c.member('merlon',a+j,a+j+1,y+1,y+1.85,z-.3,z+.3)


def grate(c,x,y):
    # A grille narrower than its chase; separate falls on a common spindle.
    for j in range(-5,6):
        z = .4*j
        c.member('bridge_pin',x-2.08,x-1.92,y+2.6,y+7,z-.08,z+.08,grate_iron=(x,'bar',j))
    for j in range(10):
        b = y+3+.42*j
        c.member('bridge_pin',x-1.92,x-1.8,b,b+.13,-2.1,2.1,grate_iron=(x,'rail',j))
    c.mesh('bridge_pin',trimesh.creation.cylinder(.19,7,sections=24).apply_translation(
        (x-.8,y+8.6,0)),grate_iron=(x,'shaft'))
    for s in (-1,1):
        z = s*2
        c.mesh('chamber_board',trimesh.creation.cylinder(1.17,.32,sections=48).apply_translation(
            (x-.8,y+8.6,z)),grate_iron=(x,s,'wheel'))
        for side,b in [(-1,7),(1,4.6)]:
            u = x-.8+side*1.2
            start = len(c.placements)
            chain(c,(u,y+b,z),(u,y+8.6,z),side,'hoist')
            for p in c.placements[start:]:
                p.parameters.pop('tackle')
                p.parameters['grate_iron'] = (x,s,side,p.parameters.pop('link'))
        c.member('light_sill',x,x+.8,y+3.1,y+4.6,z-.38,z+.38,grate_iron=(x,s,'weight'))
        c.member('buttress',x-1.15,x-.45,y+5,y+8.6,3.2*s-.3,3.2*s+.3)


def chamber(c,x,y):
    for u in range(-5,6,2):
        c.run('plinth','z',0,x+u,20,-12,y-.5,2)
    c.slab('wall_walk',x-6,x+6,-10,10,y-.5,y,guard=(x,0))
    for s in (-1,1):
        face = Voids(y)
        face.arch(0,2.2,y,y+2.15,.38,f'road:{x}:{s}','gate_arch')
        for i in (-8,-5,-2,2,5,8):
            face.arch(i,.61,y+5.9,y+8,.36,f'light:{x}:{s}:{i}','gate_arch')
        c.run('gate_tower','z',0,x+5.5*s,20,y,y+10.5,1,face,flood_gate=True)
        wall = Voids(y)
        for i in (-3,0,3):
            wall.arch(i,.6,y+6,y+8,.36,f'watch:{x}:{s}:{i}','gate_arch')
        c.run('keep_wall','x',x,9.5*s,10,y,y+10.5,1,wall,flood_gate=True)
        door = Voids(y)
        door.arch(-4,1,y,y+2.2,.35,f'stair:{x}:{s}','gate_arch')
        c.run('inner_wall','x',x,3.4*s,10,y,y+4.6,.8,door,flood_gate=True)
        c.run('buttress','z',7*s,x+4.5,2,y,y+4.6,1)
        c.run('buttress','x',x,10.3*s,4,-12,y+10,.6)
        for j in range(25):
            u,b = x-4+.32*j,y+.2*(j+1)
            c.member('drum_step',u,u+.32,y,b,7*s-1,7*s+1,flood_step=(x,s,j))
            c.member('parapet',u,u+.32,b,b+.95,6.15*s-.15,6.15*s+.15)
    c.slab('tower_deck',x-5,x+5,-9,9,y+4.6,y+5,guard=(x,1),cutouts=[
        (x-4,x+4,-8,-6),(x-4,x+4,6,8),(x-2.3,x-1.6,-2.3,2.3),
        (x-.1,x+.9,-2.5,-1.5),(x-.1,x+.9,1.5,2.5)])
    for u in (-3.5,2.5):
        c.arch_head('inner_wall','z',0,x+u,.8,3,y+1.2,.4,
                    voussoir_role='chamber_wedge',flood=(x,u))
    grate(c,x,y)
    for u in (-4,4):
        c.run('inner_wall','z',0,x+u,18,y+10,y+10.5,.8)
    c.slab('tower_deck',x-6,x+6,-10,10,y+10.5,y+11)
    c.battlement(x-6,x+6,-10,10,y+11,1,1,.6)
    for s in (-1,1):
        c.banner(x,s*8,y+11)
        c.ring('mural_tower',x,s*14,4,.95,-12,y+13)
        c.drum('tower_deck',x,s*14,y+13,y+13.45,4)
        c.ring('parapet',x,s*14,4,.6,y+13.45,y+14.4)
        for j in range(12):
            c.ring('merlon',x,s*14,4,.6,y+14.4,y+15.4,arc=(j*.5236,j*.5236+.29))


def flutburg(c):
    start = len(c.placements)
    for a,h in STAGES:
        weir(c,a,h)
        chamber(c,a+18,h+2.4)
    c.shift(start,0,Z)


def keys(parts):
    for p in parts:
        d = p.parameters
        for field in ('flood_step','grate_iron'):
            if field in d:
                yield d[field]
        if d.get('keystone'):
            if 'flood' in d:
                yield d['flood']
            if d.get('flood_gate'):
                yield d['opening_id']


def lanes():
    def lane(l,r,b,f,y):
        return Bounds((l,y,Z+b),(r,y+2,Z+f))
    for a,h in STAGES:
        x,y = a+18,h+2.4
        for j in range(16):
            yield lane(a+4,a+8,12-2*j,14-2*j,-7-.32*j)
        for j in range(12):
            yield lane(a+j,a+j+1,-1,1,h+.2*(j+1))
        yield lane(x-6,x+6,-1,1,y)
        yield lane(x-4.6,x-4,-7.5,7.5,y)
        yield lane(x+4,x+4.9,-7.5,7.5,y+5)
        for s in (-1,1):
            for j in range(25):
                yield lane(x-4+.32*j,x-4+.32*(j+1),7*s-.5,7*s+.5,y+.2*(j+1))
            yield lane(x-4,x+4,4.6*s-.6,4.6*s+.6,y+5)


def faults(boxes):
    local = [b for b in boxes if b.high[0]>366]
    for lane in lanes():
        nearby = [b for b in local if b.low[1]<lane.high[1] and b.high[1]>=lane.low[1]-1e-5
                  and b.low[0]<lane.high[0] and b.high[0]>lane.low[0]]
        if any(lane.intersects(b) for b in nearby) or not paved_below(lane,nearby):
            yield lane
