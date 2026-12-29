"""Taubenstein: segregated post roads fold back under a five-roost skyline."""
from math import tau

from .castle import Castle
from .erzfall import curtain
from .grammar import Bounds, paved_below
from .historic import Voids, oriented_profile
from .schema import BuildRequest

SIDES = (-1, 1)
RINGS = ((50, 13), (32, 19))


def portals(x):
    v = Voids(0)
    z, y = (6, 2) if x == -50 else (18, 4)
    for s in SIDES:
        v.arch(s*z, 2.1, y, y+4, .6, f'post:{s}:{x}', 'gate_arch')
    return v


def turns():
    # End the flat aprons flush against each inclined run.
    yield -54, -42, 4, 8, 2
    yield -46, -23, 16, 20, 4
    yield -27, -19, 4, 8, 6


def slopes(s):
    yield 'x', -66, 6*s, 1, 0
    yield 'z', 8*s, -44, s, 2
    yield 'z', 16*s, -25, -s, 4


def roads(c, s):
    for a,b,l,r,h in turns():
        z = s*(l+r)/2
        c.run('plinth','x',(a+b)/2,z,b-a,0,h-.5,4)
        c.slab('wall_walk',a,b,z-2,z+2,h-.5,h,apron=(s,h))
    for axis,start,cross,d,y in slopes(s):
        n = 12 if axis=='x' else 8
        for i in range(n):
            h = y+2*i/n
            u = start+i*d
            if h:
                c.run('bridge_bed',axis,u+d/2,cross,1,-.5 if not y else 0,h-.5,4)
            for j in range(4):
                # The soffit is level on each ashlar bed; only the tread slopes.
                p = [(0,h-.5),(d,h-.5),(d,h+2/n),(0,h)]
                c.mesh('bridge',oriented_profile(p,1,axis,u,cross+j-1.5),road=(s,y,i,j))
            for t in SIDES:
                p = [(0,h),(d,h+2/n),(d,h+2/n+1),(0,h+1)]
                c.mesh('parapet',oriented_profile(p,.35,axis,u,cross+t*1.8))


def roost(c,x,z,y,r):
    # Stagger the flight holes on successive tiers; a continuous projecting
    # landing shelf sits under each row, rather than plugs painted on a drum.
    gaps = []
    n = int(r*4)
    for i in range(6):
        h = y+2+i
        gaps.extend(((j+.25+.5*(i%2))*tau/n,.24/r,h,h+.55) for j in range(n))
        c.ring('corbel',x,z,r+.38,.48,h-.16,h,perch=(x,z,i))
    c.ring('corner_turret',x,z,r,.72,y,y+8,gaps)
    c.drum('turret_deck',x,z,y+8,y+8.5,r+.2)
    c.cone_roof('turret_roof',x,z,y+8.5,y+11+2*r,r+.65,16)
    c.banner(x,z,y+11+2*r)


def dispatch(c):
    c.run('plinth','x',-3,0,30,0,5.5,10)
    for s in SIDES:
        c.run('plinth','x',-3,s*7.5,30,0,5.5,5)
    c.slab('tower_deck',-18,12,-10,10,5.5,6,apron='hall')
    for s in SIDES:
        v = Voids(0)
        for j in (-1,0,1):
            v.arch(j*1.8,.52,17,20,.28,f'west:{s}:{j}','window_arch')
        x = -3+s*15.5
        c.run('keep_wall','z',0,x,8,0,23,1,v)
        for t in SIDES:
            w = Voids(0)
            if s<0:
                w.arch(-1.35*t,1.55,6,10,.4,f'postern:{t}','door_arch')
            c.run('keep_wall','z',7.5*t,x,7,0,17,1,w)
        # Five arcaded bays support a second register of paired lights.
        high,low = Voids(6),Voids(0)
        for j in range(5):
            x = -15+6*j
            high.arch(x+3,2.35,6,12,.55,f'order:{s}:{j}','door_arch')
            for t in SIDES:
                high.arch(x+3+t, .65,17,18.5,.32,f'pair:{s}:{j}:{t}','window_arch')
            low.arch(x+3,1.25,8,11,.5,f'aisle:{s}:{j}','window_arch')
            for t in SIDES:
                c.run('pilaster','x',x+t*2.68,3*s,.56,6,11.5,1.4)
                c.member('chamber_hood',x+t*2.68-.32,x+t*2.68+.32,11.5,12,3*s-.84,3*s+.84)
            # Pigeonhole sorting benches lining the outside walls.
            for k in range(6):
                a = x-2+k*.8
                c.member('bridge_leaf',a-.055,a+.055,6,8,8.3*s-.6,8.3*s+.6)
            for k in range(4):
                c.member('chamber_board',x-2.1,x+2.1,6.45+k*.5,6.54+k*.5,8.3*s-.63,8.3*s+.63)
            for k in range(5):
                c.member('banner',x-1.85+k*.8,x-1.36+k*.8,7.04,7.25,8.3*s-.48,8.3*s+.48)
        c.run('inner_wall','x',-3,3*s,30,6,23,1,high)
        c.run('keep_wall','x',-3,9.75*s,30,0,17,1.5,low)
        c.slab('tower_deck',-19,13,6.75*s-3.25,6.75*s+3.25,17,17.5)
        for t in SIDES:
            x,z = -3+t*15,11.8*s
            c.ring('mural_tower',x,z,2.7,.85,0,22)
            c.drum('tower_deck',x,z,22,22.5,2.7)
            roost(c,x,z,22.5,2.7)
    for i in range(30):
        for s in (-1,0,1):
            r = 2.75 if s else 2.5
            c.arch_head('inner_wall','z',6.25*s,i-17.5,1,r,13.75 if s else 20,.5,
                        voussoir_role='archivolt' if i%6==0 else 'chamber_wedge',barrel=(s,i))
    c.slab('tower_deck',-19,13,-3.5,3.5,23,23.5)
    roost(c,-3,0,23.5,3.5)


def build_document():
    c = Castle(BuildRequest(product='norman-castle',detail='concept',seed=19,parameters={'variation':0}))
    c.slab('motte',-67,53,-53,53,-1,0,module=2,cutouts=[(-66,-54,-8,-4),(-66,-54,4,8)])
    for r,h in RINGS:
        curtain(c,r,h,portals)
    for s in SIDES:
        c.slab('motte',-66,-54,6*s-2,6*s+2,-1,-.5)
        roads(c,s)
    dispatch(c)
    return c.document({'typology':'Taubenstein','wards':RINGS})


def lanes():
    for s in SIDES:
        for axis,start,cross,d,y in slopes(s):
            n = 12 if axis=='x' else 8
            for i in range(n):
                a = min(start+i*d,start+(i+1)*d)
                h = y+2*(i+1)/n
                x,z,w,l = (a,cross-1,1,2) if not y else (cross-1,a,2,1)
                yield Bounds((x,h,z),(x+w,h+3,z+l))
        for a,b,l,r,h in turns():
            z = s*(l+r)/2
            yield Bounds((a,h,z-1),(b,h+3,z+1))
            for x in ([-44] if h==2 else [-25] if h==6 else [-44,-25]):
                yield Bounds((x-1,h,z-2),(x+1,h+3,z+2))
        yield Bounds((-19,6,6.15*s-.8),(11,9,6.15*s+.8))
    yield Bounds((-17,6,-1),(11,9,1))
    for x in range(-15,10,6):
        yield Bounds((x-1,6,-7),(x+1,9,7))


def faults(boxes):
    near = [b for b in boxes if b.low[1]<9 and b.high[1]>0 and b.low[0]<12 and b.low[2]<21 and b.high[2]>-21]
    for lane in lanes():
        local = [b for b in near if lane.overlap(b,0)>1e-5 and lane.overlap(b,2)>1e-5]
        if any(lane.intersects(b) for b in local) or not paved_below(lane,local):
            yield lane
