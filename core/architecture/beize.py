"""Die Beize: north hawking stair, three descending mews and open flying court."""
from math import ceil
from .historic import Voids
from .grammar import Bounds, paved_below

AXIS = -45 + 1.5*33/7


def falconry(c,X,Y,Z):
    def x(u):
        return X(AXIS+u)

    def bed(role,a,b,l,r,h,t,**tags):
        n = ceil((Y(t)-Y(h))/.7)
        for j in range(n):
            c.slab(role,x(min(a,b)),x(max(a,b)),Z(l),Z(r),Y(h+(t-h)*j/n),Y(h+(t-h)*(j+1)/n),**tags)

    def arcade(axis,u,z,w,h,t,n,r):
        along,cross,f,d = (x(u),Z(z),X,Z(.6)) if axis=='x' else (Z(z),x(u),Z,X(.6))
        v = Voids(Y(h))
        for j in range(n):
            v.arch(f(w*((j+.5)/n-.5)),min(f(r),Y(t)-Y(h)-1.3),Y(h),Y(t)-f(r)-.68,.3,
                   f'beize:{axis}:{u}:{z}:{h}:{j}','rib')
        c.run('tower' if h<12 else 'hall',axis,along,cross,f(w),Y(h),Y(t),d,v,
              grade='concept',hawk_arch=True)

    def viaduct(z,w,h,n):
        for a,b in ((-12,4),(4,h-.45)):
            arcade('x',0,z,w,a,b,n,.32*w/n)

    def stair(z,h,count):
        for j in range(count):
            level = h-.17*(j+1)
            start = z+.4*j
            bed('stair',-1.8,1.8,start,start+.4,h-.17*count-.45,level,hawk_step=(z,j))
            for s in (-1,1):
                bed('dress',s*1.45,s*1.8,start,start+.4,level,level+.96)

    bed('pavement',-1.8,1.8,11.6,16,21.6,22.05)
    stair(16,22.05,30)
    bed('pavement',-1.8,1.8,28,32,16.5,16.95)
    for s in (-1,1):
        for l,r,h in ((12,16,22.05),(16,32,16.95)):
            arcade('z',1.5*s,(l+r)/2,r-l,-12,h-.45,(r-l)//4,1.35)
            if l==12:
                bed('dress',1.45*s,1.8*s,l,r,h,h+1)
        bed('dress',1.45*s,1.8*s,28,32,16.95,17.95)
    # Each landing opens into six individual bow-perch stalls behind barred lights.
    for i in range(3):
        z,h = 32+16*i,16.95-1.7*i
        for j in (1,4,8,11):
            viaduct(z+j,9,h,3)
        bed('pavement',-4.5,4.5,z,z+12,h-.45,h)
        stair(z+12,h,10)
        viaduct(z+14,3.6,h-1.7,1)
        for s in (-1,1):
            for u in (1.55,4.2):
                arcade('z',u*s,z+6,12,h,h+5,3,1.29)
            for j in range(4):
                bed('hall',1.85*s,3.9*s,z+4*j-.16,z+4*j+.16,h,h+5)
            for j in range(3):
                at = z+2+4*j
                for k in range(-5,6):
                    bed('press_iron',4.1*s,4.22*s,at+.22*k-.045,at+.22*k+.045,h,h+4.5,hawk_bar=(i,s,j,k))
                for k in (-1,1):
                    bed('gate',2.9*s,3.1*s,at+.69*k-.09,at+.69*k+.09,h,h+1.15)
                bed('gold',2.85*s,3.15*s,at-.83,at+.83,h+1.15,h+1.36,hawk_perch=(i,s,j))
            c.roof_plane('roof',[(x(s*u),Y(h+t),Z(z+a)) for u,t,a in
                                 ((4.7,5,0),(4.7,5,12),(0,8,12),(0,8,0))],thickness=.22)
        bed('dress',-4.5,4.5,z,z+12,h+5,h+5.2)
    # A double order around a clear 26 m square; raised square corner lanterns.
    h = 11.85
    bed('pavement',-1.8,1.8,80,88,h-.45,h)
    for s in (-1,1):
        arcade('z',1.5*s,84,8,-12,h-.45,2,1.4)
        bed('dress',1.45*s,1.8*s,80,88,h,h+1)
    for z in range(89,124,3):
        viaduct(z,36,h,9)
    bed('terrace',-18,18,88,124,h-.45,h)
    for s in (-1,1):
        for u in (13.3,17.7):
            for a,b,n,r in ((h,20,7,1.39),(20,25,14,.57)):
                arcade('x',0,106+s*u,26,a,b,n,r)
                arcade('z',s*u,106,26,a,b,n,r)
        bed('roof',13*s,18*s,93,119,25,25.5)
        z = 106+s*15.5
        bed('roof',-13,13,z-2.5,z+2.5,25,25.5)
        for side in (-1,1):
            u = side*15.5
            for d in (-2.2,2.2):
                for a,b,n,r in ((h,25,1,1.75),(25,31,2,.78)):
                    arcade('x',u,z+d,5,a,b,n,r)
                    arcade('z',u+d,z,5,a,b,n,r)
            bed('cornice',u-2.7,u+2.7,z-2.7,z+2.7,31,31.6)
            corners = [(-3,-3),(-3,3),(3,3),(3,-3)]
            for (a,b),(d,e) in zip(corners,corners[1:]+corners[:1]):
                c.roof_plane('spire',[(x(u+a),Y(31.6),Z(z+b)),(x(u+d),Y(31.6),Z(z+e)),
                                      (x(u),Y(43),Z(z))],thickness=.18)
            c.lathe('gold',x(u),Z(z),[(Y(42.7),X(.18)),(Y(43.5),X(.4)),(Y(45),X(.04))])
        # Paired lure poles leave the centreline unobstructed.
        c.lathe('gate',x(6*s),Z(106),[(Y(h),X(.85)),(Y(13),X(.36)),(Y(21),X(.15))])
        bed('gold',s*3,s*6.3,105.85,106.15,21,21.25)
        bed('press_iron',3.2*s,3.3*s,105.95,106.05,17,21)
        c.lathe('lapis',x(3.25*s),Z(106),[(Y(16),X(.1)),(Y(16.6),X(.5)),(Y(17),X(.12))],hawk_lure=s)


COUNTS = dict(hawk_step=60,hawk_bar=198,hawk_perch=18,hawk_lure=2,
              hawk_key=10+3*(24+2+12)+4+216+168+48)


def signature(p):
    q = p.parameters
    if q.get('hawk_arch') and q.get('keystone'):
        return 'hawk_key',q['opening_id']
    for tag in COUNTS:
        if tag in q:
            return tag,q[tag]


def intact(parts):
    groups = {k:set() for k in COUNTS}
    for p in parts:
        key = signature(p)
        if key:
            groups[key[0]].add(key[1])
    return all(len(groups[k])==n for k,n in COUNTS.items())


def route():
    def lane(a,b,l,r,h):
        return Bounds((AXIS+a,12+h,-r),(AXIS+b,14.05+h,-l))
    yield lane(-.45,.45,3,16,22.05)
    for z,h,count in ((16,22.05,30),(44,16.95,10),(60,15.25,10),(76,13.55,10)):
        for j in range(count):
            yield lane(-.45,.45,z+.4*j,z+.4*(j+1),h-.17*(j+1))
        end = z+.4*count
        yield lane(-.45,.45,end,{28:44,48:60,64:76,80:123}[end],h-.17*count)
    for i in range(3):
        for j in range(3):
            at = 34+16*i+4*j
            yield lane(-2.6,2.6,at-.45,at+.45,16.95-1.7*i)
    yield lane(-17,17,101.85,102.75,11.85)


def clear(boxes):
    for f in route():
        near = [b for b in boxes if b.overlap(f,0)>0 and b.overlap(f,2)>0]
        if not paved_below(f,near) or any(b.intersects(f) for b in near):
            return False
    return True
