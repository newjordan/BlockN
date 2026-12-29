"""Spitalfels: a continuous litter road from the field to the high ward."""
from .castle import Castle
from .erzfall import curtain
from .grammar import Bounds, paved_below
from .historic import Voids, oriented_profile
from .schema import BuildRequest

RINGS = ((50,14),(30,21))


def gate(x):
    h = 2 if x == -50 else 4
    v = Voids(0)
    v.arch(0,2.1,h,h+4,.6,f'triage:{x}','gate_arch')
    return v


def road(c):
    for k in range(3):
        a = -67+20*k
        for i in range(14):
            x = a+i
            h = 2*k+i/7
            if h>0:
                c.run('bridge_bed','z',0,x+.5,4,-.5,h-.5,1)
            for j in range(4):
                # Inclined beds and upstands have the same pitch and end planes.
                for role,z,w,b,t in [('bridge',j-1.5,1,-.5,0)]+(
                        [('parapet',1.84*(1 if j else -1),.32,0,1)] if j in (0,3) else []):
                    profile = [(u,h+u/7+v) for u,v in [(0,b),(1,b),(1,t),(0,t)]]
                    c.mesh(role,oriented_profile(profile,w,'x',x,z),incline=(k,i,j,role))
        x = a+14
        end = x+(6 if k<2 else 4)
        y = 2*k+2
        c.run('plinth','x',(x+end)/2,0,end-x,0,y-.5,4)
        c.slab('wall_walk',x,end,-2,2,y-.5,y,landing=k)


def cot(c,x,y,z,tag):
    for s in (-1,1):
        for t in (-1,1):
            u,v = x+s*.51,z+t*1.05
            c.member('bridge_leaf',u-.08,u+.08,y,y+.53,v-.08,v+.08,cot=(*tag,s,t))
    c.member('chamber_board',x-.64,x+.64,y+.53,y+.69,z-1.25,z+1.25,cot=(*tag,'bed'))
    c.member('light_sill',x-.56,x+.56,y+.69,y+.89,z-1.2,z+1.2,cot=(*tag,'pad'))
    c.member('banner',x-.57,x+.57,y+.89,y+.95,z-.8,z+.35)
    c.member('light_sill',x-.44,x+.44,y+.89,y+1.08,z+.55,z+1)


def terrace(c,r,y,s):
    x = -r+4
    z = 11*s
    c.run('plinth','z',z,x,18,0,y-.5,6)
    c.slab('tower_deck',x-3,x+3,z-9,z+9,y-.5,y,landing=(r,s))
    for t in (-1,1):
        v = Voids(y)
        for j in range(-6,7,3):
            v.arch(j,.8,y+1,y+3,.32,f'ward:{r}:{s}:{t}:{j}','window_arch')
        c.run('inner_wall','z',z,x+t*2.7,16,y,y+7,.6,v)
        door = Voids(y)
        if s!=t:
            door.arch(-1.65,1.15,y,y+3,.2,f'ward:{r}:{s}','door_arch')
        c.run('gate_tower','x',x,z+8.5*t,6,y,y+7,1,door)
    for i in range(16):
        c.arch_head('inner_wall','x',x,z-7.5+i,1,2.4,y+4.2,.4,voussoir_role='chamber_wedge',clinic=(r,s,i))
    c.slab('tower_deck',x-3,x+3,z-9,z+9,y+7,y+7.5)
    c.battlement(x-3,x+3,z-9,z+9,y+7.5,1,1,.6)
    for j in range(5):
        cot(c,x+1.35,y,z-6+3*j,(r,s,j))


def reservoir(c):
    for z in (-3,3):
        c.run('buttress','x',5,z,26,0,2.5,1)
    for z in (-6,0,6):
        c.slab('light',-8,18,z-2.5,z+2.5,0,.55)
        for i in range(26):
            c.arch_head('inner_wall','z',z,i-7.5,1,2.5,2.5,.5,voussoir_role='chamber_wedge',cistern=(z,i))
    for z in (-8.75,8.75):
        c.run('plinth','x',5,z,26,0,2.5,.5)
    c.slab('tower_deck',-9,18,-9,9,5.5,6,landing='high')


def donjon(c):
    reservoir(c)
    for s in (-1,1):
        v = Voids(0)
        if s<0:
            v.arch(0,2,6,10,.5,'admit','door_arch')
        for z in range(-6,7,3):
            v.arch(z,.86,13,16,.36,f'loft:{s}:{z}','window_arch')
        c.run('keep_wall','z',0,5+13.5*s,22,0,23,1,v)
        v = Voids(0)
        for j in range(8):
            x = -5.5+3*j
            v.arch(x-5,.86,7,11,.42,f'bed:{s}:{j}','window_arch')
            cot(c,x,6,6*s,('high',s,j))
        c.run('keep_wall','x',5,10*s,26,0,23,2,v)
        for t in (-1,1):
            x,z = 5+14*t,12*s
            c.ring('corner_turret',x,z,2.8,.92,0,29)
            c.drum('turret_deck',x,z,29,29.5,2.8)
            c.cone_roof('turret_roof',x,z,29.5,39,3.2,12)
            c.banner(x,z,39)
    for i in range(26):
        x = -7.5+i
        rib = i%6==0
        radius = 8.25 if rib else 9
        if rib:
            for s in (-1,1):
                c.run('pilaster','x',x,8.625*s,1,6,13,.75)
                c.drum('chamber_hood',x,8.63*s,12.5,13,.7)
        c.arch_head('inner_wall','z',0,x,1,radius,13,10-radius,
                    voussoir_role='archivolt' if rib else 'chamber_wedge',infirmary=i,rib=rib)
    c.slab('tower_deck',-9,19,-11,11,23,23.5)
    c.battlement(-9,19,-11,11,23.5,1,1,.65)


def build_document():
    c = Castle(BuildRequest(product='norman-castle',detail='concept',seed=13,parameters={'variation':0}))
    c.slab('motte',-68,53,-53,53,-1,0,module=2,cutouts=[(-67,-53,-2,2),(-47,-33,-2,2),(-27,-13,-2,2)])
    for x in (-67,-47,-27):
        c.slab('motte',x,x+14,-2,2,-1,-.5)
    for j,(r,h) in enumerate(RINGS):
        curtain(c,r,h,gate)
        for s in (-1,1):
            terrace(c,r,2+2*j,s)
    road(c)
    donjon(c)
    return c.document({'typology':'Spitalfels','wards':RINGS})


def lanes():
    for k in range(3):
        x = -67+20*k
        for i in range(14):
            y = 2*k+(i+1)/7
            yield Bounds((x+i,y,-1),(x+i+1,y+2.4,1))
        y = 2*k+2
        yield Bounds((x+14,y,-1),(x+(20 if k<2 else 18),y+2.4,1))
        if k<2:
            yield Bounds((x+18.65,y,-18),(x+19.95,y+2.4,18))
    yield Bounds((-9,6,-1),(17,8.4,1))
    for j in range(8):
        x = -5.5+j*3
        yield Bounds((x-.8,6,-4.7),(x+.8,8.4,4.7))


def faults(boxes):
    near = [b for b in boxes if b.low[1]<8.4 and b.high[1]>0 and b.low[2]<18 and b.high[2]>-18 and b.low[0]<18]
    for lane in lanes():
        local = [b for b in near if lane.overlap(b,0)>1e-5 and lane.overlap(b,2)>1e-5]
        if any(lane.intersects(b) for b in local) or not paved_below(lane,local):
            yield lane
