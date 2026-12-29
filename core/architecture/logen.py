"""Königslogen: split imperial stair and five inhabited boxes over the east aisle."""
from math import cos, sin, pi
from .festspiel import AXIS, FLOOR
from .historic import Voids, oriented_profile
from .grammar import Bounds, paved_below


def build(c, X, Y, Z, bed):
    def x(u):
        return X(AXIS+u)

    def arc(axis,u,z,w,n,h,t,r):
        a,b,f,d = (x(u),Z(z),X,Z(.8)) if axis=='x' else (Z(z),x(u),Z,X(.8))
        v = Voids(Y(h))
        for i in range(n):
            v.arch(f(w*((i+.5)/n-.5)),f(r),Y(h),Y(t)-f(r)-.98,.31,
                   f'loge:{axis}:{u}:{z}:{h}:{i}', 'gold' if h>=30 else 'rib')
        c.run('hall',axis,a,b,f(w),Y(h),Y(t),d,v,grade='concept',loge_arch=True)

    # Three superposed viaduct orders. Two independent flights leave a music
    # gallery between them; the upper landing turns back along the old facade.
    for z in range(31,58,3):
        for h,t in ((-12,0),(0,11),(11,21.6)):
            arc('x',23,z,18,4,h,t,1.59)
    bed('pavement',14,32,30,58,21.6,FLOOR)
    for h,t,n,r in ((FLOOR,30,4,1.5),(30,36,8,.68)):
        for z in (30.4,57.6):
            arc('x',23,z,18,n,h,t,r)
        arc('z',31.6,44,26.4,6 if n==4 else 12,h,t,r)
    for u in (17,26):
        for i in range(45):
            h = FLOOR+(30-FLOOR)*(i+1)/45
            z = 35+.4*i
            bed('terrace',u,u+4,z,z+.4,FLOOR,h-.16)
            bed('stair',u,u+4,z,z+.4,h-.16,h,loge_rise=(u,i))
            for v in (u,u+3.8):
                bed('gate',v,v+.2,z,z+.4,h,h+.8)
                bed('gold',v,v+.2,z,z+.4,h+.8,h+.96)
    for u in (16.5,21.5,25.5,30.5):
        arc('z',u,44,18,4,FLOOR,29.55,1.53)
    for a,b in ((14,17),(21,26),(30,31.2)):
        bed('pavement',a,b,35,53,29.55,30)
    arc('x',23,55,18,4,FLOOR,29.55,1.5)
    bed('pavement',14,31.2,53,57.2,29.55,30)
    for u in (16.8,21.2,25.8,30.2):
        bed('dress',u-.12,u+.12,35,53,30,31)
    for a,b in ((14,17),(21,26),(30,31.2)):
        bed('dress',a,b,35,35.2,30,31)
    # Polychrome barrel with deeper transverse ribs at four-metre centres.
    for i in range(28):
        for j in range(33):
            profile = [(X((9+.4*d)*cos(k*pi/33)),Y(36+(5+d-.5*(i%4==0 and not d))*sin(k*pi/33)))
                       for k,d in ((j,0),(j,1),(j+1,1),(j+1,0))]
            role = 'gold' if j==16 else 'gate' if i%4==0 else 'web'
            c.mesh(role,oriented_profile(profile,Z(1),'x',x(22.8),Z(30.5+i)),loge_vault=(i,j))
    # Upper portals at odd metres are existing clerestory openings. The front
    # order stands clear of both the last audience seat and the aisle below.
    arc('z',10.5,45,20,5,FLOOR,29.55,1.35)
    bed('pavement',10,13.2,35,55,29.55,30)
    arc('z',10.5,45,20,5,30,35.5,1.41)
    bed('lapis',10,10.4,35,55,30,30.8)
    bed('gold',9.9,10.5,35,55,30.8,30.98)
    bed('lapis',9.8,13.2,35,55,35.5,36)
    for i in range(6):
        z = 35+4*i
        bed('gate',10.9,13.2,z-.12,z+.12,30,31.2)
        if i<5:
            for j in (-1,1):
                v = z+2+j*.96
                bed('gold',11,11.85,v-.41,v+.41,30,30.46,loge_seat=(i,j))
                bed('lapis',11.72,11.85,v-.41,v+.41,30.46,31.4)


COUNTS = dict(loge_key=108+24+18+16+4+10,loge_vault=924,loge_rise=90,loge_seat=10)


def mark(p):
    q = p.parameters
    if q.get('loge_arch') and q.get('keystone'):
        return 'loge_key',q['opening_id']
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
    def lane(a,b,l,r,h=30):
        return Bounds((AXIS+a,h+12,-r),(AXIS+b,h+14.05,-l))
    yield lane(11.5,28.4,31.65,32.35,FLOOR)
    for u in (19,28):
        yield lane(u-.4,u+.4,32,35,FLOOR)
        for i in range(45):
            yield lane(u-.4,u+.4,35+.4*i,35+.4*(i+1),FLOOR+(30-FLOOR)*(i+1)/45)
    yield lane(15,28.4,53,54)
    yield lane(14.7,15.5,36.6,54)
    for z in range(37,54,4):
        yield lane(11.1,15.5,z-.32,z+.32)


def faults(boxes):
    band = [b for b in boxes if b.high[1]>33 and b.low[1]<45 and b.low[2]<-31 and b.high[2]>-55
            and b.low[0]<AXIS+29 and b.high[0]>AXIS+11]
    for f in routes():
        near = [b for b in band if b.overlap(f,0)>0 and b.overlap(f,2)>0]
        if not paved_below(f,near) or any(b.intersects(f) for b in near):
            yield f
