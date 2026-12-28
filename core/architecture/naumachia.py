"""Porphyra: three annular barrels beneath the sea games of a fortified triconch."""
from collections import Counter
from math import ceil, cos, sin, pi
import numpy as np
from .historic import sector_mesh, oriented_profile
from .sinai import station
from .stone_routes import blocked

A = pi/24


def naumachia(c):
    start = len(c.placements)
    z = c.z0-c.narthex-c.outer-36

    def bed(x,v,w,d,y,Y,tag,role='pier'):
        c.ashlar(role,(x,(y+Y)/2,z+v),(w,Y-y,d),games=tag)

    c.slab('floor',-6,6,z+29.8,z+36,-.4,0,1,games='approach')
    for i in range(48):
        a,b = (i-.5)*A,(i+.5)*A

        def wedge(tag,r,R,y,Y,role='pier',u=a,v=b):
            n = ceil(R*(v-u)/2.25)
            k = ceil((Y-y)/2.1)
            for h in range(n):
                for l in range(k):
                    m = sector_mesh(0,z,r,R,u+(v-u)*h/n,u+(v-u)*(h+1)/n,
                                    y+(Y-y)*l/k,y+(Y-y)*(l+1)/k,segments=1)
                    c.mesh(role,m,games=tag,bay=i)

        for r in range(14):
            wedge('pool',max(.01,r),r+1,3.6,3.8,'floor')
        for r in range(14,30):
            wedge('quay',r,r+1,-.4,0,'floor')
        for r in (14,19,24,29):
            # Break the three outer bearing walls on twelve common radii.
            gate = r>14 and not i%4
            for j in range(10):
                y = .5*j
                if gate and j<6:
                    for u in (a,b-A*.18):
                        wedge('jamb',r,r+1,y,y+.5,'pier',u,u+A*.18)
                else:
                    wedge('lintel' if gate and j==6 else 'wall',r,r+1,y,y+.5)
        for r in (17,22,27):
            # Sweep the two end profiles of each voussoir onto radial joint planes.
            for j in range(13):
                l,h = pi*j/13,pi*(j+1)/13
                def block(tag,profile,role):
                    for side in (0,1):
                        m = oriented_profile(profile,1,'x',0,0)
                        for p in m.vertices:
                            t = a+A/2*(side+int(p[2]>0))
                            p[0],p[2] = p[0]*cos(t), z+p[0]*sin(t)
                        c.mesh(role,m,games=tag,bay=i,ring=r)
                p,q = [(r+2*cos(t),2.5+2*sin(t)) for t in (l,h)]
                block('key' if j==6 else 'arch',[p,q,(r+1.65*cos(h),2.5+1.65*sin(h)),
                                                (r+1.65*cos(l),2.5+1.65*sin(l))],'vault')
                block('backing',[p,q,(q[0],5),(p[0],5)],'haunch')
            for side in (-1,1):
                edge = r-2 if side<0 else r+1.65
                if i%4:
                    wedge('springer',edge,edge+.35,0,2.5)
                else:
                    for u in (a,b-A*.18):
                        wedge('springer',edge,edge+.35,0,2.5,'pier',u,u+A*.18)
        for j in range(16):
            r = 14+j
            dais = 10<=i<=14 and j>=8
            aisle = i%6==0 and not dais
            n = 2 if aisle else 1
            for k in range(n):
                top = 11.4 if dais else 5.64+.36*(j+(k+1)/n)
                u = r+k/n
                wedge('core',u,u+1/n,5,top-.25,'platform')
                wedge('loge' if dais else 'tread' if aisle else 'seat',u,u+1/n,top-.25,top,'floor')
        if i in (0,24):
            continue
        wedge('parapet',29.6,30,11.4,12.3,'cornice')
        for u in (a,a+A/2):
            wedge('merlon',29.6,30,12.3,13,'pier',u,u+A/4)
    station(c,0,z+26,11.4,0)
    for s in (-1,1):
        for j in range(60):
            x = s*(47.78-.3*j)
            y = .19*(j+1)
            bed(x,0,.3,3,max(0,y-.4),y,('rise',s,j),'floor')
            for t in (-1,1):
                if y>.4:
                    bed(x,1.2*t,.3,.6,0,y-.4,'cheek')
                bed(x,1.35*t,.3,.3,y,y+.85,'rail','cornice')
    # Sea aqueduct, continuing above the rake on progressively shorter piers.
    for j in range(8):
        v = -59+6*j
        for s in (-1,1):
            radius = abs(v+2.7*s)
            foot = 0 if radius>30 else 5.64+.36*(int(radius)-13)
            bed(0,v+2.7*s,2,.6,foot,13.5,'abutment')
        for lane in (-.5,.5):
            c.arch('window_arch','z',z+v,lane,2.4,13.5,.6,f'games.{j}.{lane}',1)
        bed(0,v,2,6,16.5,16.9,('invert',j),'floor')
        for s in (-1,1):
            bed(.85*s,v,.3,6,16.9,17.6,'lip')
        bed(0,v,1.4,6,16.9,17.25,'water','floor')
    bed(0,-13.8,1.4,.4,3.8,17.25,'fall','floor')


    for p in c.placements[start:]:
        x,y,v = p.position
        p.position = x,y+.4,v
        if p.parameters.get('games') in ('pool','water','fall'):
            p.material = (53,150,163,255)
            p.substance = "glazed-tile"


def intact(parts):
    counts = Counter()
    for p in parts:
        d = p.parameters
        counts[d.get('games')] += 1
        if d.get('sinai')=='cap':
            counts['cap'] += 1
        if d.get('keystone') and str(d.get('opening_id')).startswith('games.'):
            counts['bridge'] += 1
    return (counts['key']==288 and counts['bridge']==16 and counts['cap']==288 and
            counts['tread']==432 and counts['loge']==80 and counts['fall'] and
            all(counts['invert',j] for j in range(8)) and
            all(counts['rise',s,j] for s in (-1,1) for j in range(60)))


def local_route():
    for t in np.arange(384)*A/8:
        for r in (17,22,27):
            yield r*cos(t),r*sin(t),0
    for v in np.arange(17,36,.25):
        yield 0,v,0
    for s in (-1,1):
        for j in range(60):
            yield s*(47.78-.3*j),0,.19*(j+1)
        for j in range(32):
            yield s*(14.25+.5*j),0,5.82+.18*j
    for v in np.arange(22.1,29.5,.25):
        yield 0,v,11.4


def route():
    for x,v,y in local_route():
        yield x,v,y+.4


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z+36]-[0,0,z],route())
