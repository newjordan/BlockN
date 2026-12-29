"""Sielstein: three stop gates protecting a barrel-vaulted pump undercroft."""
from .castle import Castle
from .erzfall import RINGS, curtain
from .grammar import Bounds, paved_below
from .historic import Voids
from .schema import BuildRequest


def port(x):
    h = 1+(-x-26)//6
    v = Voids(0)
    v.arch(0,2,h-1,h+3,.5,f'flood:{x}','gate_arch')
    for s in (-1,1):
        v.arch(4*s,1.25,h,h+3,.45,f'dry:{x}:{s}','door_arch')
    return v


def defence(c,x,h,lift):
    # Two cheek towers carry the hoist bridge in front of the curtain.
    a = x-2
    for s in (-1,1):
        z = 8*s
        c.ring('gate_tower',x-4,z,3,1,0,h+11)
        c.drum('tower_deck',x-4,z,h+11,h+11.5,3)
        c.ring('parapet',x-4,z,3,.6,h+11.5,h+12.5)
        for j in range(10):
            c.ring('merlon',x-4,z,3,.6,h+12.5,h+13.5,arc=(j*.628,j*.628+.34))
        c.run('gate_guide','x',a,2.25*s,2,0,h+7,.5)
        c.run('bridge_pin','x',a,1.5*s,.16,h+lift+2,h+7,.16)
    c.run('gate_header','z',0,a,14,h+7,h+8,2)
    c.crenellate('merlon','z',-7,7,a-.6,h+8,.8)
    for i in range(6):
        b = h-1+lift+i*.5
        c.member('bridge_leaf',a-.2,a+.2,b,b+.5,-2,2,leaf=(x,i))
    # Scour channel and two dry paths share a stepped retaining core.
    for i in range(11):
        u = x-7+i*.4
        y = h+2-i*.2
        end = u+.4 if i<10 else x+5
        if y>1:
            c.run('plinth','x',(u+end)/2,0,end-u,0,y-1,10)
        c.slab('light',u,end,-2,2,y-1,y-.85,race=(x,i))
        for s in (-1,1):
            z = s*3.5
            c.slab('stair',u,end,z-1.5,z+1.5,y-1,y,walk=(x,i,s))
            if i<10:
                c.member('parapet',u,end,y,y+.75,2*s-.15,2*s+.15)


def pumps(c):
    for x in (-15,-11,-7,-3):
        c.member('chamber_joist',x-.35,x+.35,7,7.6,-6,6,pump=(x,'beam'))
        c.run('chamber_shaft','x',x,0,1,1,6.6,1)
        c.drum('chamber_hood',x,0,6.6,7,.95)
        for s in (-1,1):
            z = s*5.5
            c.ring('plinth',x,z,1.4,.45,1,2)
            c.drum('light',x,z,1,1.2,.95)
            c.drum('bridge_socket',x,z,1.2,3,.55,pump=(x,s,'cylinder'))
            c.drum('bridge_pin',x,z,3,7,.17,pump=(x,s,'rod'))
            c.drum('chamber_hood',x,z,2.7,3,.7)


def donjon(c):
    c.slab('tower_deck',-21,2,-10,10,0,1,walk='hall',cutouts=[(-21,-16,-2,2)])
    c.slab('light',-21,-16,-2,2,0,.15,race='sump')
    for s in (-1,1):
        x = -9+10.5*s
        v = Voids(1)
        if s<0:
            for j in (-1,1):
                v.arch(j*4,1.4,1,5,.5,f'pump:{j}','gate_arch')
            v.arch(0,2,1,4,.4,'inlet','gate_arch')
        for y in (19,28):
            for z in range(-6,7,3):
                v.arch(z,.8,y,y+4,.4,f'east:{s}:{y}:{z}','window_arch')
        c.run('keep_wall','z',0,x,20,1,36,1,v)
        v = Voids(1)
        for y in (19,28):
            for j in range(-6,7,3):
                v.arch(j,.85,y,y+4,.4,f'side:{s}:{y}:{j}','window_arch')
        c.run('keep_wall','x',-9,9*s,20,1,36,2,v)
        for t in (-1,1):
            u = -9+11*t
            c.ring('corner_turret',u,11*s,2.5,.8,0,39)
            c.drum('turret_deck',u,11*s,39,39.5,2.5)
            c.drum('turret_roof',u,11*s,39.5,47,2.8,.1)
            c.banner(u,11*s,47)
    for i in range(20):
        c.arch_head('inner_wall','z',0,-18.5+i,1,8,8,.9,voussoir_role='chamber_wedge',barrel=i)
    for y in (16.9,26,36):
        c.slab('tower_deck',-20,2,-10,10,y,y+.5)
    c.battlement(-20,2,-10,10,36.5,1,1,.7)
    pumps(c)


def build_document():
    c = Castle(BuildRequest(product='norman-castle',detail='concept',seed=13,parameters={'variation':0}))
    c.slab('motte',-57,52,-52,52,-1,0,module=2)
    for j,(r,height) in enumerate(RINGS):
        curtain(c,r,height,port)
        defence(c,-r,5-2*j,j)
    donjon(c)
    return c.document({'typology':'Sielstein','wards':RINGS})


def lanes():
    for s in (-1,1):
        z = s*3.85
        for j,(r,_) in enumerate(RINGS):
            for i in range(11):
                a = -r-7+i*.4
                y = 7-2*j-i*.2
                yield Bounds((a,y,z-.65),(a+.4 if i<10 else -r+5,y+2.4,z+.65))
        yield Bounds((-21,1,z-.65),(-16.5,3.4,z+.65))
        yield Bounds((-17,1,3*s-.65),(0,3.4,3*s+.65))
    yield Bounds((-.95,1,-3.5),(.55,3.4,3.5))


def faults(boxes):
    near = [b for b in boxes if b.low[1]<9.4 and b.high[1]>.99 and abs(b.low[2])<10 and b.low[0]<1]
    for l in lanes():
        local = [b for b in near if l.overlap(b,0)>1e-5 and l.overlap(b,2)>1e-5]
        if any(l.intersects(b) for b in local) or not paved_below(l,local):
            yield l


def connected(parts):
    """Load path from each beam through both rods; stop boards span each throat."""
    def joins(a,b):
        return (a and b and abs(a.high[1]-b.low[1])<1e-5 and
                min(a.overlap(b,i) for i in (0,2))>.1)
    for x in (-15,-11,-7,-3):
        for s in (-1,1):
            rod = parts.get((x,s,'rod'))
            if not joins(parts.get((x,s,'cylinder')),rod) or not joins(rod,parts.get((x,'beam'))):
                return False
    for j,(r,_) in enumerate(RINGS):
        for i in range(6):
            b = parts.get((-r,i))
            if not b or abs(b.low[1]-(4-j+i*.5))>1e-5 or b.low[2]>-2 or b.high[2]<2:
                return False
    return True
