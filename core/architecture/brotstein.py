"""Brotstein: a rising bake street across three wards and the ration gorge."""
from .castle import Castle
from .erzfall import RINGS, curtain
from .grammar import Bounds, paved_below
from .historic import Voids
from .schema import BuildRequest


def gate(x):
    h = (x+62)//6
    v = Voids(0)
    v.arch(0,2,h,h+3,.6,f'bread:{x}','gate_arch')
    if x==-50:
        for s in (-1,1):
            v.arch(12*s,1.6,0,3,.5,f'sack:{s}','gate_arch')
    return v


def hoist(c,s):
    z = 12*s
    for x in (-48.5,-43.5):
        for t in (-1,1):
            c.run('pilaster','x',x,z+t*2,.8,0,15,.8)
        c.run('light_sill','z',z,x,5,15,15.5,1)
    for t in (-1,1):
        c.run('gate_tower','x',-46,z+t*2,6,15.5,17,.8)
        c.crenellate('merlon','x',-49,-43,z+t*2,17,.8)
    c.slab('tower_deck',-49,-43,z-2.5,z+2.5,17,17.5)
    c.run('bridge_pin','x',-46,z,6,14,14.5,.5)
    # Paired counter-running cages: the loaded deck exchanges at the mill loft.
    for t in (-1,1):
        a = -46+t*1.1
        h = 10.7 if t==s else .35
        c.member('bridge_pin',a-.15,a+.15,14,14.3,z-1.5,z+1.5)
        c.member('bridge_leaf',a-.95,a+.95,h-.35,h,z-1.5,z+1.5,lift=(s,t,'deck'))
        for j in (-1,1):
            c.member('bridge_pin',a-.08,a+.08,h,14,z+j*1.35-.08,z+j*1.35+.08,lift=(s,t,j))
        for j in range(3):
            c.drum('chamber_board',a,z+j-.98,h,h+1,.44)
    c.slab('wall_walk',-49,-43,min(14*s,s*7.8),max(14*s,s*7.8),10.2,10.7,
           cutouts=[(-48.1,-43.9,z-1.55,z+1.55)])


def battery(c,x,h,s):
    # Two deep barrel ovens share a central pier. The end bay is a smoke well.
    for a in (x-1.5,x+1.5):
        c.run('plinth','z',6.5*s,a,5,h,h+.9,3)
        for j in range(4):
            c.arch_head('inner_wall','x',a,(4.5+j)*s,1,1,h+1.65,.5,
                        voussoir_role='chamber_wedge',oven=(a,s,j))
        for t in (-1,1):
            c.run('inner_wall','z',6*s,a+t*1.25,4,h+.9,h+1.65,.5)
        for t in (-1,1):
            c.run('inner_wall','z',8.5*s,a+t,1,h+.9,h+3.15,1)
        top = h+11+(a>x)*2
        for z in (8*s,9*s):
            c.run('gate_tower','x',a,z,1.8,h+3.15,top,.4)
        for t in (-1,1):
            c.run('gate_tower','z',8.5*s,a+t*.7,.6,h+3.15,top,.4)
        c.ring('light_sill',a,8.5*s,1.24,.5,top,top+.6)
    c.run('keep_wall','x',x,9.25*s,6,h,h+3.15,.5)
    for a in (x-2.6,x+2.6):
        c.run('buttress','z',5*s,a,2,h+3.15,h+3.6,.8)
        if s>0:
            c.arch_head('inner_wall','z',0,a,.8,4,h+3.6,.6,
                        voussoir_role='gate_arch',loft=a)
    if s>0:
        c.slab('tower_deck',x-3,x+3,-7.8,7.8,h+8.2,h+8.7,
               cutouts=[(a-1,a+1,t*8.5-1,t*8.5+1) for a in (x-1.5,x+1.5) for t in (-1,1)])


def mess(c):
    for j in range(6):
        v = Voids(-5)
        for a in (-8,0,8):
            v.arch(a,3,-5,1,.7,f'ration:{a}:{j}','chamber_wedge')
        c.run('bridge_bed','x',0,j-2.5,26,-5,5.5,1,v)
    c.slab('bridge_bed',-13,13,-3,3,5.5,6,road='span')
    c.battlement(-13,13,-3,3,6,1,1,.6,faces='fb')
    c.slab('tower_deck',13,24,-10,10,5.5,6,road='mess')
    for s in (-1,1):
        v = Voids(-5)
        if s<0:
            v.arch(0,2,6,10,.5,'dining','gate_arch')
        for y in (17,26):
            for z in range(-6,7,3):
                v.arch(z,.8,y,y+3,.4,f'loophole:{y}:{z}:{s}','gate_arch')
        c.run('keep_wall','z',0,18.5+s*5,20,-5,33,1,v)
        v = Voids(-5)
        for x in (-3,0,3):
            v.arch(x,.9,7,11,.4,f'high:{s}:{x}','gate_arch')
        c.run('keep_wall','x',18.5,9.5*s,9,-5,33,1,v)
        for j in range(5):
            z = s*(1+1.4*j)
            c.member('chamber_board',15,22,6.85,7.1,z+s*2-.6,z+s*2+.6)
            for x in (15.5,21.5):
                c.member('pilaster',x-.2,x+.2,6,6.85,z+s*2-.4,z+s*2+.4)
            c.arch_head('inner_wall','x',18.5,s*(.9+1.8*j),1.8,4.5,11,.5,
                        voussoir_role='chamber_wedge',dining=(s,j))
        c.banner(18,s*6,33.5)
    for y in (16,25,33):
        c.slab('tower_deck',13,24,-10,10,y,y+.5)
    c.battlement(13,24,-10,10,33.5,1,1,.7)


def build_document():
    c = Castle(BuildRequest(product='norman-castle',detail='concept',seed=13,parameters={'variation':0}))
    for a,b,z,w in [(-58,-13,0,52),(13,52,0,52),(-13,13,31,21),(-13,13,-31,21)]:
        c.slab('motte',a,b,z-w,z+w,-1,0,module=2)
    for j,(r,height) in enumerate(RINGS):
        curtain(c,r,height,gate)
        h = 2*j+2
        for i in range(10):
            a = -r-5+i*.4
            c.member('stair',a,a+.4,0,h-1.8+i*.2,-2,2,rise=(r,i))
        c.slab('wall_walk',-r-1,-r+7 if j<2 else -13,-2,2,h-.5,h,road=r)
        c.run('plinth','x',-r+3 if j<2 else -r+4,0,8 if j<2 else 10,0,h-.5,4)
        for s in (-1,1):
            c.run('plinth','x',-r+4,6*s,6,0,h,8)
            battery(c,-r+4,h,s)
    for s in (-1,1):
        hoist(c,s)
    mess(c)
    return c.document({'typology':'Brotstein garrison bakery','wards':RINGS})


def lanes():
    yield Bounds((-58,0,-1),(-55,2.4,1))
    for j,(r,_) in enumerate(RINGS):
        h = 2*j+2
        for i in range(10):
            a = -r-5+i*.4
            y = h-1.8+i*.2
            yield Bounds((a,y,-1),(a+.4,y+2.4,1))
        yield Bounds((-r-1,h,-1),(-r+7,h+2.4,1))
        for s in (-1,1):
            for x in (-r+2.5,-r+5.5):
                yield Bounds((x-.6,h,2*s-2),(x+.6,h+2.4,2*s+2))
    yield Bounds((-19,6,-1),(22,8.4,1))
    for s in (-1,1):
        yield Bounds((-57,0,12*s-1),(-48.1,2.4,12*s+1))


def faults(boxes):
    near = [b for b in boxes if b.low[1]<8.4 and b.high[1]>=-1e-5 and abs(b.low[2])<15 and b.low[0]<23]
    for l in lanes():
        local = [b for b in near if l.overlap(b,0)>1e-5 and l.overlap(b,2)>1e-5]
        if any(l.intersects(b) for b in local) or not paved_below(l,local):
            yield l
