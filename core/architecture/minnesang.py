"""Minnesang: a royal crossing over the gorge to antiphonal choir terraces."""
from math import ceil, pi, sin, cos
from .historic import Voids, oriented_profile
from .hesperides import CENTER
from .grammar import Bounds
from .echo import clear as passage


SIDES = (-1, 1)


def court(c, X, Y, Z):
    def x(a):
        return X(CENTER+a)

    def bed(role,a,b,l,r,h,t,**tags):
        n = ceil((t-h)/.7)
        for i in range(n):
            c.slab(role,x(min(a,b)),x(max(a,b)),Z(-r),Z(-l),
                   Y(h+(t-h)*i/n),Y(h+(t-h)*(i+1)/n),module=1.2,
                   **{key:(value,i) for key,value in tags.items()})

    def arcade(axis,a,z,w,h,t,n,r):
        along,cross,f,d = (x(a),Z(-z),X,Z(.8)) if axis=='x' else (Z(-z),x(a),Z,X(.8))
        v = Voids(Y(h))
        for i in range(n):
            v.arch(f((i-(n-1)/2)*w/n),f(r),Y(h),Y(t)-f(r)-.69,.29,
                   f'minnesang:{axis}:{a}:{z}:{h}:{i}','rib')
        c.run('tower' if h<0 else 'hall',axis,along,cross,f(w),Y(h),Y(t),d,v,
              grade='concept',minnesang=True)

    def canopy(start,length,radius,h,lift,n):
        for i in range(length):
            for k in range(n):
                profile = [(X((radius+.4*d)*cos(m*pi/n)),Y(h+(lift+.4*d)*sin(m*pi/n)))
                           for m,d in ((k,0),(k,1),(k+1,1),(k+1,0))]
                role = 'gold' if k==n//2 else 'rib' if i%4==0 else 'lapis' if k%4 else 'serpent'
                c.mesh(role,oriented_profile(profile,Z(1),'x',x(0),Z(-start-i-.5)),
                       song_shell=(start,i,k))

    for s in SIDES:
        arcade('z',2*s,308,24,-11,3.29,3,3.35)
        arcade('z',2*s,308,24,3.69,8.69,6,1.48)
        bed('dress',1.6*s,2.4*s,296,320,3.69,4.55)
    bed('pavement',-2.4,2.4,296,320,3.29,3.69)
    canopy(296,24,2,8.69,2,15)
    # Transverse substructure; the royal box projects above the two descent flights.
    for z in range(321,356,2):
        arcade('x',0,z,33.6,-11,-.31,7,1.84)
    bed('pavement',-16.8,16.8,320,356,-.31,.09)
    for z in (320.4,323.6):
        arcade('x',0,z,16,.09,3.29,5,1.08)
    bed('pavement',-8,8,320,324,3.29,3.69)
    for s in SIDES:
        arcade('z',3.6*s,328,8,.09,3.29,3,.92)
        bed('pavement',0,4*s,324,332,3.29,3.69)
        bed('gold',3.7*s,4*s,324,332,3.69,4.56)
        bed('gate',s,3*s,329,330,3.69,4.16)
        bed('gold',s,3*s,329,329.2,4.16,5.32)
        for i in range(20):
            z = 324+.4*i
            h = 3.69-.18*(i+1)
            if i<19:
                bed('stair',4*s,7*s,z,z+.4,.09,h,song_step=(s,-1,i))
            bed('dress',7*s,7.35*s,z,z+.4,.09,h+.85)
        arcade('z',16.4*s,338,36,.09,12.09,9,1.45)
        arcade('z',16.4*s,338,36,12.09,18.09,9,1.54)
        # Each six-rise flight breaks onto an aisle behind the previous rank.
        for j in range(3):
            a = 4+4*j
            h = .09+1.08*(j+1)
            for i in range(6):
                bed('stair',(a+.4*i)*s,(a+.4*i+.4)*s,343,345,.09,h-.18*(5-i),song_step=(s,j,i))
            bed('pavement',(a+2.4)*s,(a+4)*s,343,345,.09,h)
            for l in (334,345):
                bed('terrace',a*s,(a+4)*s,l,l+9,.09,h)
                for k in range(8):
                    z = l+.55+k*1.12
                    bed('gate',(a+1)*s,(a+1.7)*s,z-.48,z+.48,h,h+.47,chorister=(s,j,l,k))
                    bed('gold',(a+1.7)*s,(a+1.84)*s,z-.49,z+.49,h,h+1.26)
                    bed('rib',a*s,(a+.27)*s,z-.49,z+.49,h,h+.94)
    bed('gold',-4,4,331.72,332,3.69,4.56)
    for s in SIDES:
        c.run("tower","x",x(12*s),Z(-320.4),X(8),Y(.09),Y(3.69),Z(.8),grade="concept")
    for z in (320.4,355.6):
        arcade('x',0,z,32,3.69 if z<330 else .09,18.09,5,2.64)
    canopy(320,36,16.4,18.09,10,41)
    for k in range(-18,19):
        t = 6+3*cos(k*pi/9)+abs(k)*.21
        c.lathe('gold',x(k*.43),Z(-354.58),[(Y(.09),X(.19)),(Y(t),X(.19))])
        c.drum('gate',x(k*.43),Z(-354.58),Y(t),Y(t+.28),X(.21),song_pipe=k)


def intact(parts):
    counts = dict(song_shell=1836,song_step=570,chorister=96,song_pipe=37)
    seen = {k:set() for k in counts}
    keys = set()
    for p in parts:
        q = p.parameters
        if q.get('minnesang') and q.get('keystone'):
            keys.add(q['opening_id'])
        for k in q.keys() & seen.keys():
            seen[k].add((q[k],p.position) if k=="song_step" else q[k])
    return len(keys)==206 and all(len(seen[k])==n for k,n in counts.items())


def route():
    def lane(a,b,l,r,h):
        return Bounds((CENTER+min(a,b),12+h,l),(CENTER+max(a,b),14.1+h,r))
    yield lane(-.5,.5,294,331.6,3.69)
    yield lane(-6,6,322,323,3.69)
    yield lane(-6,6,332,333,.09)
    yield lane(-.5,.5,332,354,.09)
    yield lane(-4,4,343.5,344.5,.09)
    for s in SIDES:
        yield lane(5*s,6*s,322,324,3.69)
        for i in range(20):
            yield lane(5*s,6*s,324+.4*i,324.4+.4*i,3.69-.18*(i+1))
        for j in range(3):
            a = 4+4*j
            h = .09+1.08*(j+1)
            for i in range(6):
                yield lane((a+.4*i)*s,(a+.4*i+.4)*s,343.5,344.5,h-.18*(5-i))
            yield lane((a+2.4)*s,(a+4)*s,343.5,344.5,h)
            yield lane((a+2.6)*s,(a+3.6)*s,334,354,h)


def clear(boxes):
    return passage(boxes,route(),minimum=11)
