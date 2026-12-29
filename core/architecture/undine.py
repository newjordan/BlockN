"""Undine: a three-temperature bath palace stepping down from the organ tribune."""
from math import pi, sin, cos
from .historic import Voids, oriented_profile, sector_mesh
from .hesperides import CENTER
from .grammar import Bounds
from .echo import clear as passage


LEVELS = (27.45, 20.97, 14.49)
SIDES = (-1, 1)


def baths(c, X, Y, Z):
    def x(a):
        return X(CENTER+a)

    def flags(role,a,b,l,r,h,t,**tags):
        c.slab(role,x(min(a,b)),x(max(a,b)),Z(-r),Z(-l),Y(h),Y(t),**tags)

    def arcade(axis,a,z,width,h,t,n,r):
        along,cross,scale,d = (x(a),Z(-z),X,Z(.8)) if axis=='x' else (Z(-z),x(a),Z,X(.8))
        v = Voids(Y(h))
        for i in range(n):
            v.arch(scale((i-(n-1)/2)*width/n),scale(r),Y(h),Y(t)-scale(r)-.68,.27,
                   f'undine:{axis}:{a}:{z}:{h}:{i}','rib')
        c.run('tower' if h<14 else 'hall',axis,along,cross,scale(width),Y(h),Y(t),d,v,
              grade='concept',undine=True)

    # The two outer doors of the music gallery lead onto a high transfer bridge.
    flags('pavement',-18,18,191.4,196,27.05,27.45)
    for z in (192,195.5):
        arcade('x',0,z,36,-11,27.05,7,2)
    for s in SIDES:
        for z in range(198,224,4):
            arcade('x',s*12,z,12,-11,14.09,3,1.52)
        for j,h in enumerate(LEVELS):
            flags('pavement',6*s,18*s,196,224,h-.4,h)
            for u in (6.4,17.6):
                arcade('z',s*u,210,28,h,h+6.08,7,1.39)
            for z in (196.4,206,214,223.6):
                arcade('x',s*12,z,10.4,h,h+6.08,3,1.18)
            # Paired immersion fonts, stepped marble lips and a contrasting water line.
            for z in (201,219):
                for k,(r,R,b,t) in enumerate(((1.8,2.45,0,.3),(1.8,2.15,.3,.68),(1.76,2.23,.68,.8))):
                    for m in range(24):
                        role = 'gold' if k==2 else ('lapis','serpent','rib')[j]
                        c.mesh(role,sector_mesh(x(12*s),Z(-z),X(r),X(R),m*pi/12,(m+1)*pi/12,
                               Y(h+b),Y(h+t)),font_stone=(s,j,z,k,m))
                c.drum('lake',x(12*s),Z(-z),Y(h),Y(h+.59),X(.9),sides=48)
                for m in range(12):
                    c.mesh('lake',sector_mesh(x(12*s),Z(-z),X(.9),X(1.8),m*pi/6,(m+1)*pi/6,
                           Y(h),Y(h+.59),segments=4))
        flags('roof',6*s,18*s,196,224,33.53,33.93)
        for u in (6.4,17.6):
            flags('cornice',s*(u-.5),s*(u+.5),196,224,33.93,34.25)
        flags('pavement',2*s,6*s,208,212,20.57,20.97)
        arcade('x',4*s,210,4,-11,20.57,1,1.45)

    # A continuous spillway: lower nappe of each weir touches the following tread.
    for j,z0 in enumerate((196,212)):
        for i in range(36):
            z = z0+i/3
            h = LEVELS[j]-.18*(i+1)
            for s in SIDES:
                flags('stair',2*s,6*s,z,z+1/3,h-.4,h,royal_step=(s,j,i))
                flags('dress',1.6*s,2*s,z,z+1/3,h-.4,h+.4)
            flags('basalt',-1.6,1.6,z,z+1/3,h-.4,h-.1)
            flags('stream',-1.6,1.6,z,z+1/3,h-.1,h+.09,weir=(j,i))
            for a in (-5.6,-1.8,1.8,5.6):
                c.run('tower','x',x(a),Z(-z-1/6),X(.55),Y(12),Y(h-.4),Z(1/3),grade='concept')
    for z in range(197,224,2):
        if z not in (209,211):
            arcade('x',0,z,12,-11,12,3,1.5)
    arcade('x',0,210,4,-11,20.57,1,1.45)
    for z,h in ((208,20.97),(224,14.49)):
        flags('basalt',-2,2,z,z+4,h-.4,h-.1)
        flags('stream',-1.6,1.6,z,z+4,h-.1,h+.09)
        for s in SIDES:
            flags('gold',1.6*s,2*s,z,z+4,h-.1,h+.36)

    # Cold hall: deep pool between two clerestories; nine submerged steps at the far end.
    for z in range(225,253,3):
        arcade('x',0,z,24,-11,12.47,5,1.85)
    flags('basalt',-12,12,224,252,12.47,12.87)
    for i in range(3):
        flags('rib',-2,2,224,228,12.87+.405*i,13.275+.405*i)
    for i in range(4):
        flags('lake',-5,5,228,245,12.87+.35*i,13.22+.35*i)
    for i in range(9):
        h=12.87+.18*(i+1)
        for j in range(i+1):
            flags('stair',-5,5,245+i/3,245+(i+1)/3,h-.18*(j+1),h-.18*j,pool_rise=i)
        if h<14.27:
            for j in range(3):
                flags('lake',-5,5,245+i/3,245+(i+1)/3,h+(14.27-h)*j/3,h+(14.27-h)*(j+1)/3)
    for s in SIDES:
        for a,b,l,r in ((2,12,224,228),(5,12,228,248),(0,12,248,252)):
            for i in range(4):
                flags('pavement' if i==3 else 'rib',s*a,s*b,l,r,12.87+i*.405,12.87+(i+1)*.405)
        for u in (8,11.6):
            for h,t in ((14.49,22),(22,28)):
                arcade('z',u*s,238,28,h,t,7,1.45)
        flags('roof',8*s,12*s,224,252,28,28.47)
    for z in (224.4,251.6):
        arcade('x',0,z,15.2,14.49,22,5,1.13)
        arcade('x',0,z,15.2,22,28,5,1.13)
    for i in range(35):
        for k in range(25):
            profile=[(X((7.6+.8*d)*cos(pi*j/25)),Y(28+(7+.8*d)*sin(pi*j/25)))
                     for j,d in ((k,0),(k,1),(k+1,1),(k+1,0))]
            role='gold' if k==12 else 'rib' if i%5==2 else 'lapis' if k%4==0 else 'web'
            c.mesh(role,oriented_profile(profile,Z(.8),'x',x(0),Z(-224.4-.8*i)),bath_vault=(i,k))


def intact(parts):
    counts = dict(font_stone=864,royal_step=144,weir=72,pool_rise=9,bath_vault=875)
    seen = {k:set() for k in counts}
    keys = set()
    for p in parts:
        q=p.parameters
        if q.get('undine') and q.get('keystone'):
            keys.add(q['opening_id'])
        for k in q.keys() & seen.keys():
            seen[k].add(q[k])
    return len(keys)==377 and all(len(seen[k])==n for k,n in counts.items())


def route():
    def lane(a,b,l,r,h):
        return Bounds((CENTER+min(a,b),12+h,l),(CENTER+max(a,b),14.1+h,r))
    for s in SIDES:
        yield lane(15.6*s,16.4*s,189,195,27.45)
        yield lane(3*s,16.4*s,193,194,27.45)
        yield lane(3*s,4*s,193,196,27.45)
        for j,z in enumerate((196,212)):
            for i in range(36):
                yield lane(3*s,4*s,z+i/3,z+(i+1)/3,LEVELS[j]-.18*(i+1))
        yield lane(3*s,4*s,208,212,20.97)
        yield lane(11.6*s,12.4*s,193,198,27.45)
        yield lane(8.4*s,12.4*s,197.6,198.4,27.45)
        yield lane(3*s,12.4*s,209,211,20.97)
        yield lane(8.4*s,9*s,222,227,14.49)
        for h in LEVELS:
            yield lane(8.4*s,9*s,198,222,h)
        yield lane(2.7*s,3.3*s,224,227,14.49)
        yield lane(3*s,10*s,226,227,14.49)
        yield lane(6*s,7*s,226,250,14.49)
    yield lane(-7,7,249,250,14.49)


def clear(boxes):
    return passage(boxes, route())
