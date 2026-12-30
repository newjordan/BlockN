"""Les Écluses — tidal stair, suspended weighbridge and abbey corn lofts."""
from math import pi
from .hortus import site, arcade
from .stone_routes import blocked


def ecluse(c):
    x,z = site(c)
    floor,cap = 'cloister_floor','pier_capital'
    gold,oak,iron = (237,170,62),(134,64,36),(55,69,77)

    def bed(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z-t),(w,h,d),ecluse=tag)

    def part(tag,u,t,y,w,d,h,color):
        c.add('bell_beam',(x+u,c.b+y+h/2,z-t),(w,h,d),ecluse=tag)
        c.placements[-1].material = (*color,255)

    bay = arcade(c,x,z,bed,'ecluse')
    for t in range(3,24,6):
        bed('deck',0,t,-.6,6,6,.6,floor)
        bay(0,t,0)
        for s in (-1,1):
            bed('rail',s*2.65,t,0,.7,6,.8,cap)
            if t<12:
                c.arch('nave_arcade',x+s*2.6,c.b-12,z-t,6,11.4,.8,.52,pi/2)
            else:
                # Equal-arm balances hung inside the river arcades.
                u = 1.85*s
                bed('foot',u,t,0,.6,.7,.65)
                part('standard',u,t,.65,.18,.16,2,oak)
                part('beam',u,t,2.5,.2,3.4,.15,gold)
                for a in (-1,1):
                    v = t+1.34*a
                    part('chain',u,v,1.23,.08,.08,1.27,iron)
                    part('pan',u,v,1.1,.94,.94,.13,gold)
                    for b in (-1,1):
                        part('weight',u+b*.23,v,1.23,.32,.6,.36,iron if a<0 else oak)
    for u in (-2.6,0,2.6):
        c.arch('nave_arcade',x+u,c.b-12,z-18,12,11.4,.8,.86,pi/2)

    # Three aisles; two levels of grain bins flank the cart road.
    for t in range(27,48,6):
        for u in (-6,0,6):
            bay(u,t,0)
            bed('quay',u,t,-12,6,6,12,floor)
        for s in (-1,1):
            if t!=27:
                c.window('clerestory_frame',x+s*9,c.b,z-t,5.4,7.6,.42,pi/2,lights=3)
                for y in (0,1.65):
                    bed('bin',s*7,t,y,3.6,5,1,cap)
                    for i in range(4):
                        for j in range(6):
                            part('corn',s*7-1.2+.8*i,t-2+.8*j,y+1,.69,.69,.65,(233,161+j*9,75))
            bed('spur',s*9.52,t+3,-12,1.04,1.2,21)
            c.spire(x+s*9.52,c.b+9,z-t-3,1.9,6,'pinnacle')
    for u in (-6,0,6):
        c.window('clerestory_frame',x+u,c.b,z-48,5.4,7.6,.42,lights=3)

    # Suspended loading cage; the paired outriggers bear on the quay and
    # return beneath the first west bay. Two independent lines reach the tray.
    for s in (-1,1):
        u = -7+s*1.15
        bed('crane',u,24.6,0,.7,.9,6)
        part(('jib',s),u,22.5,6,.42,7,.45,oak)
        part(('rope',s),u,20,-2,.11,.11,8,gold)
        part(('runner',s),u,20,-2.24,.38,2.4,.24,iron)
        for a in (-1,1):
            bed('dolphin',u,22.75+a*.4,-12,.6,.6,11.9)
    for i in range(8):
        part(('tray',i),-7,18.95+i*.3,-2,2.6,.3,.15,oak)
    for i in range(3):
        for j in range(3):
            part('load',-7.65+.65*i,19.35+.65*j,-1.85,.6,.6,.88,gold)

    # Lock heads spaced 16 m apart. Each pair of mitre leaves meets upstream;
    # a stepped water edge follows their plan rather than crossing the doors.
    for k in range(4):
        u,y = -4-16*k,-5-1.5*k
        for s in (-1,1):
            bed('bank',u,18+s*5,-12,16,2,8-1.5*k)
        for j in range(16):
            offset = .25*min(j,15-j)
            t = 14.25+.5*j
            for i in range(8):
                part(('water',k,j,i),u+offset-7+2*i,t,y-.25,2,.5,.25,(38,133+4*k,157))
            if k<3:
                for r in range(8):
                    part(('leaf',k,j,r),u-8+offset,t,y-2+.34*r,.48,.5,.34,oak if r%3 else iron)
        if not k:
            bed('landing',-10.5,26,-12,3,4,12,floor)
        if k:
            for i in range(16):
                bed('step',u+7.75-.5*i,26,-12,.5,4,12-3*k+3-.1875*(i+1),'approach_step')
            bed('towpath',u-4,26,-12,8,4,12-3*k)
        # Flat-bottomed lighter with raised gunwales and stacked sacks.
        center = u+1 if k else -7
        for j in range(8):
            a = center+.8*(j-3.5)
            part(('keel',k,j),a,20,y-.13,.8,3,.24,oak)
            for s in (-1,1):
                part(('wale',k,j,s),a,20+1.39*s,y+.11,.8,.22,.63,iron)
            for i in range(3):
                part('sack',a,19.2+i*.8,y+.11,.69,.69,.71,gold)
        for s in (-1,1):
            part('stem',center+3.3*s,20,y-.13,.2,3,.95,oak)


def routes():
    for j in range(94):
        yield 0,-.25-.5*j,0
    for j in range(24):
        yield -.25-.5*j,-26,0
    for k in range(1,4):
        for j in range(32):
            yield 3.75-16*k-.5*j,-26,-3*k+3-.1875*min(16,j+1)


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z]-[x,c.b-12,z]
    groups = {}
    for u,v,y in routes() if samples is None else samples:
        groups.setdefault((u//6,v//6),[]).append((u,v,y+12))
    lo,hi = local.min(1),local.max(1)
    for (i,j),points in groups.items():
        mask = ((lo[:,0]<=6*i+6.001)&(hi[:,0]>=6*i-.001)&
                (lo[:,2]<=6*j+6.001)&(hi[:,2]>=6*j-.001))
        yield from blocked(local[mask],points)
