"""Sternwarte: the north meridian from Victoria to an open transit slit."""
from math import pi, sin, cos, tau
from .historic import Voids, oriented_profile, sector_mesh
from .grammar import Bounds, paved_below
from .victoria import AXIS, H

BASE = H+5.4
TOP = BASE+10.8


def observatory(c,X,Y,Z,azimuth=pi/2):
    c.PALETTE['verdigris'] = (42,142,135,255)

    def x(a):
        return X(AXIS+a)

    def bed(role,a,b,l,r,h,t,**tags):
        c.slab(role,x(a),x(b),Z(l),Z(r),Y(h),Y(t),**tags)

    def arcade(axis,u,z,w,h,t,n,r):
        a,b,f,d = (x(u),Z(z),X,Z(.9)) if axis=='x' else (Z(z),x(u),Z,X(.9))
        v = Voids(Y(h))
        for j in range(n):
            v.arch(f(w*((j+.5)/n-.5)),f(r),Y(h),Y(t)-f(r)-1,.38,
                   f'star:{axis}:{u}:{z}:{h}:{j}','rib')
        c.run('tower',axis,a,b,f(w),Y(h),Y(t),d,v,grade='concept',star_arch=True)

    # Transverse Romanesque substructures under the chart room and rotunda.
    for z,w,h in ((156,18,BASE),(204,24,TOP)):
        for i in range(9):
            for a,b in ((-12,5),(5,19),(19,h-.5)):
                arcade('x',0,z+.5+i*2.875,w,a,b,3,w/6-.65)
        bed('pavement',-w/2,w/2,z,z+24,h-.5,h)
    for z in (156.45,179.55):
        arcade('x',0,z,18,BASE,BASE+12,3,2.2)
    for s in (-1,1):
        arcade('z',s*8.55,168,22.2,BASE,BASE+12,6,1.24)
        arcade('z',s*3,168,22.2,BASE,BASE+8,6,1.36)
        a,b = sorted((s*2.55,s*8.1))
        bed('dress',a,b,156.9,179.1,BASE+8,BASE+8.45)
        for j in range(6):
            z = 158.75+j*3.7
            a,b = sorted((s*6.25,s*7.7))
            for k in range(7):
                h = BASE+.45*k
                bed('gate',a,b,z-1.5,z+1.5,h,h+.1)
                for l in (-1.45,0,1.45):
                    bed('casement',a,b,z+l-.05,z+l+.05,h+.1,h+.45)
                for l in (-.75,.75):
                    bed('lapis' if k%2 else 'gold',a+.05,b-.05,z+l-.58,z+l+.58,h+.1,h+.31)
    for i in range(22):
        for j in range(25):
            profile = [(X((8.55+.45*d)*cos(k*pi/25)),Y(BASE+12+(5+.55*d)*sin(k*pi/25)))
                       for k,d in ((j,0),(j,1),(j+1,1),(j+1,0))]
            c.mesh('gold' if j==12 else 'gate' if i%3==0 else 'web',
                   oriented_profile(profile,Z(22.2/22),'x',x(0),Z(156.9+(i+.5)*22.2/22)))
    for j in range(25):
        a,b = [(X(8.55*cos(k*pi/25)),Y(BASE+12+5*sin(k*pi/25))) for k in (j,j+1)]
        for z in (156.65,179.35):
            c.mesh('gold' if j%4==0 else 'lapis',oriented_profile(
                [a,b,(b[0],Y(BASE+11.96)),(a[0],Y(BASE+11.96))],Z(.5),'x',x(0),Z(z)))
    # Raking gallery in six flights. Each ten-step group has its own viaduct crown.
    for i in range(6):
        z,h = 180+i*4,BASE+i*1.8
        for u in (-2,0,2):
            arcade('z',u,z+2,4,-12,12,1,1.36)
            arcade('z',u,z+2,4,12,h-.4,1,1.36)
        bed('dress',-2.45,2.45,z,z+4,h-.4,h)
        for j in range(10):
            l,t = z+j*.4,h+(j+1)*.18
            bed('stair',-2.45,2.45,l,l+.4,h,t,star_step=i*10+j)
            for s in (-1,1):
                bed('gold',s*.92-.04,s*.92+.04,l,l+.4,t,t+.035)
                for dh in (0,.5):
                    bed('gate',s*2.2-.2,s*2.2+.2,l,l+.4,t+dh,t+dh+.5)
                bed('dress',s*2.2-.26,s*2.2+.26,l,l+.4,t+1,t+1.19)

    # All radial pieces share one scaled local frame including the roller race.
    def wedge(role,r,R,a,b,h,t,ri=None,ro=None,**tags):
        mesh = sector_mesh(0,0,r,R,a,b,h,t,ri,ro)
        mesh.apply_scale([X(1),Y(1)-Y(0),Z(1)])
        mesh.apply_translation([x(0),Y(TOP),Z(216)])
        c.mesh(role,mesh,**tags)

    for i in range(48):
        a,b = i*tau/48,(i+1)*tau/48
        for j in range(16):
            if j<9 and i in range(34,38) or 3<=j<12 and i%4 in (1,2):
                continue
            wedge('gate' if j in (2,12) else 'tower',9,10,a,b,j*.5,(j+1)*.5)
        wedge('press_iron',8.8,10.2,a,b,8,8.25)
        wedge('gold',9.15,9.85,a+.024,b-.024,8.25,8.65,star_shoe=i)
        wedge('press_iron',8.8,10.2,a,b,8.65,9)
        # Slit runs over the pole; leave the polar eye free of a central plug.
        if i in (0,23,24,47):
            continue
        for j in range(20):
            r,R = 10*cos(j*pi/42),10*cos((j+1)*pi/42)
            wedge('gold' if i in (1,22,25,46) else 'verdigris',r-.22,r,a+azimuth,b+azimuth,
                  9+10*sin(j*pi/42),9+10*sin((j+1)*pi/42),R-.22,R,star_shell=(i,j))
    c.lathe('gate',x(0),Z(216),[(Y(TOP+h),X(r)) for h,r in ((0,1.6),(.6,1.6),(1,1),(4,1),(4.5,1.4))])
    bed('gold',-.55,.55,215.45,216.55,TOP+4.5,TOP+5)
    for j in range(14):
        # Brass transit tube pointing up through the northern slit.
        profile = [(Z((k*.5-2)*.6+d*.8),Y(TOP+5+(k*.5-2)*.8-d*.6))
                   for k,d in ((j,-.46),(j,.46),(j+1,.46),(j+1,-.46))]
        c.mesh('gold' if j%4==1 else 'press_iron',oriented_profile(profile,X(.86),'z',Z(216),x(0)))


COUNTS = dict(star_key=162+6+24+36,star_step=60,star_shoe=48,star_shell=880)


def mark(p):
    q = p.parameters
    if q.get('star_arch') and q.get('keystone'):
        return 'star_key',q['opening_id']
    for k in COUNTS:
        if k in q:
            return k,q[k]


def intact(parts):
    groups = {k:set() for k in COUNTS}
    for p in parts:
        pair = mark(p)
        if pair:
            groups[pair[0]].add(pair[1])
    return all(len(groups[k])==n for k,n in COUNTS.items())


def routes():
    def lane(a,b,l,r,h):
        return Bounds((AXIS+a,h+12,-r),(AXIS+b,h+14.1,-l))
    yield lane(-.7,.7,155,180,BASE)
    for i in range(6):
        z = 158.75+i*3.7
        yield lane(-5,5,z-.5,z+.5,BASE)
    for i in range(60):
        yield lane(-.7,.7,180+i*.4,180+(i+1)*.4,BASE+(i+1)*.18)
    yield lane(-.7,.7,204,212,TOP)
    for z in (212,220):
        yield lane(-4,4,z-.6,z+.6,TOP)
    for a in (-4,4):
        yield lane(a-.6,a+.6,212,220,TOP)


def faults(boxes):
    near = [b for b in boxes if b.low[2]<-154 and b.high[1]>44]
    for f in routes():
        local = [b for b in near if b.overlap(f,2)>0 and b.overlap(f,0)>0]
        if not paved_below(f,local) or any(b.intersects(f) for b in local):
            yield f
