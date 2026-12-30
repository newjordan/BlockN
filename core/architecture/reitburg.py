"""Reitburg: a mounted ascent to the crown's circular riding school."""
from math import cos, sin, pi, tau

from .castle import Castle
from .erzfall import curtain
from .grammar import Bounds, paved_below
from .historic import Voids, oriented_profile, sector_mesh
from .schema import BuildRequest

PITCH = tau/24


def gate(x):
    v = Voids(0)
    y = (74+x)/6
    v.arch(0, 3.2, y-.25, y+5, .65, f'riders:{x}', 'gate_arch')
    return v


def gallery(c):
    for i in range(48):
        x, h = i-74, i/6
        if i:
            c.run('bridge_bed','x',x+.5,0,1,-.5,h-.5,6)
        for j in range(6):
            p = [(0,h-.5),(1,h-.5),(1,h+1/6),(0,h)]
            c.mesh('bridge',oriented_profile(p,1,'x',x,j-2.5),shoe=(i,j))
        for s in (-1,1):
            if x in (-51,-50,-35,-34):
                continue
            c.run('parapet','x',x+.5,2.75*s,1,h,h+1,.5)
    # Stepped cross barrels, each five metres long between the gates.
    for k,x in enumerate((-66,-61,-56,-49,-44,-39,-33,-28)):
        n = 2 if x==-28 else 4 if x==-39 else 5
        spring = 5+(x+n+74)/6
        for s in (-1,1):
            v = Voids(0)
            v.arch(0,n*.32,spring-4,spring-2,.34,f'side:{k}:{s}','window_arch')
            c.run('buttress','x',x+n/2,s*3.5,n,0,spring,1,v)
        for j in range(n):
            c.arch_head('inner_wall','z',0,x+j+.5,1,3,spring,.65,
                        voussoir_role='archivolt' if not j else 'door_arch',passage=x+j)
        c.slab('wall_walk',x,x+n,-4,4,spring+3.65,spring+4)


def order(c):
    # Circumferential voussoirs: sweep the arch profile around the arena
    # rather than mitring straight arch heads at the crown of each pier.
    for i in range(24):
        a = i*PITCH
        x,z = 20*cos(a+PITCH/2),20*sin(a+PITCH/2)
        c.lathe('portal_shaft',x,z,[(8,.6),(14,.6),(14.4,.58),(20.4,.55),(21,.83)])
        for j in range(15):
            poly = [(r*cos(t*pi/15),21+r*sin(t*pi/15))
                    for r,ends in ((2.56,(j,j+1)),(2,(j+1,j))) for t in ends]
            m = oriented_profile(poly,1.2,'x',0,0)
            for v in m.vertices:
                b,r = a+v[0]/20,20+v[2]
                v[0],v[2] = r*cos(b),r*sin(b)
            m.fix_normals()
            c.mesh('portal_carving' if j==7 else 'archivolt',m,order=(i,j))
        c.mesh('banner',sector_mesh(0,0,19.34,19.4,a-.026,a+.026,21.9,24))
    c.ring('corbel',0,0,20.9,1.8,23.54,24)
    c.ring('keep_roof',0,0,25,5.9,24,24.6)
    c.ring('keep_roof',0,0,20.8,1,24.6,32,top_radius=12)
    c.ring('portal_carving',0,0,12.2,1.4,32,32.6)


def school(c):
    c.drum('plinth',0,0,0,7.5,2,sides=32)
    for r in range(4,27,2):
        c.ring('plinth',0,0,r,2,0,7.5)
    c.drum('tower_deck',0,0,7.5,8,26,sides=144)
    lights = [(i*PITCH,.063,15,21) for i in range(24)]
    c.ring('keep_wall',0,0,24,1.5,8,24,lights+[(pi,.17,8,15)])
    for k in range(12):
        r = 13+k*.5
        # The east seats give way to a shallow processional stair.
        for s in (-1,1):
            start = .39 if k>=6 else .14
            a,b = (start,pi-.26) if s>0 else (pi+.26,tau-start)
            c.ring('ward_step',0,0,r+.5,.5,8,8.5+k*.5,arc=(a,b))
        for j in range(2):
            u = r+j*.25
            c.ring('stair',0,0,u+.25,.25,8,8.25+k*.5+j*.25,arc=(-.14,.14))
    c.member('bridge',-26,-25.75,7.49,8,-3,3)
    order(c)
    # Royal box projects over the middle ranks; stair emerges between seats.
    for s in (-1,1):
        a,b = sorted((s*.14,s*.39))
        c.ring('plinth',0,0,19,3,8,14,arc=(a,b))
        c.ring('tower_deck',0,0,19,3,14,14.5,arc=(a,b))
        c.ring('parapet',0,0,16.4,.4,14.5,15.4,arc=(a,b))
        for t in (.16,.36):
            c.lathe('portal_shaft',16.25*cos(t),s*16.25*sin(t),[(15.4,.36),(16,.22),(19,.22),(19.5,.45)])
        for t in (.19,.26,.33):
            a = s*t
            for r,d,y,h in ((17,1,14.5,15.2),(18,.22,14.5,16.5)):
                c.mesh('banner',sector_mesh(0,0,r,r+d,a-.03,a+.03,y,h))
    c.ring('turret_roof',0,0,19.2,3.6,19.5,20,arc=(-.4,.4))
    for i in range(12):
        a = (2*i+1)*PITCH
        x,z = 24*cos(a),24*sin(a)
        c.ring('mural_tower',x,z,1.7,.7,8,26)
        c.cone_roof('turret_roof',x,z,26,32,2,12)
        c.banner(x,z,32)


def build_document():
    c = Castle(BuildRequest(product='norman-castle',detail='concept',seed=21,parameters={'variation':0}))
    c.slab('motte',-74,53,-53,53,-1,0,module=2,cutouts=[(-74,-26,-3,3)])
    c.slab('motte',-74,-26,-3,3,-1,-.5)
    for r,h in ((50,14),(34,19)):
        curtain(c,r,h,gate)
    gallery(c)
    school(c)
    return c.document({'typology':'Reitburg'})


def lanes():
    for i in range(48):
        y = (i+1)/6
        yield Bounds((i-74,y,-2),(i-73,y+4,2))
    yield Bounds((-26,8,-2),(12,12,2))
    for i in range(72):
        x,z = 10*cos(i*tau/72),10*sin(i*tau/72)
        yield Bounds((x-1,8,z-1),(x+1,12,z+1))


def faults(boxes, samples=None):
    near = [b for b in boxes if b.low[1]<12 and b.high[1]>0 and b.low[0]<13 and b.low[2]<12 and b.high[2]>-12]
    for lane in lanes() if samples is None else samples:
        local = [b for b in near if lane.overlap(b,0)>1e-5 and lane.overlap(b,2)>1e-5]
        if any(lane.intersects(b) for b in local) or not paved_below(lane,local):
            yield lane
