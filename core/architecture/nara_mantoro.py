"""Nara Mantōrō: imaginary seven-hall ascent. Y up, metres."""
from math import pi, sin, cos
from trimesh.transformations import rotation_matrix
from .akita import rod
from .kigumi import block
from .woolhall import cut_stock
from .garan import slope


def balance(span=5, rise=2, rake=.09):
    """Drop a mortised arm over the pendant, drive a level-backed tusk along X."""
    yield 'arm',cut_stock([-span,-.24,.24,span],[0,.56],[-.36,-.22,.22,.36],
                          lambda i,j,k:i!=1 or k!=1)
    stem = cut_stock([-.24,.24],[-.55,-.24,0,rise],[-.22,-.1,.1,.22],
                     lambda i,j,k:j!=1 or k!=1)
    key = block(-.94,.94,-.24,0,-.1,.1)
    for m in (stem,key):
        x,y,_ = m.vertices.T
        y[y==-.24] += rake*x[y==-.24]
    yield 'drop',stem
    yield 'tusk',key


def lamp(x,z,length):
    y = -length
    yield 'chain',rod((x,y,z),(x,0,z),.032)
    for a,b,r,c in [(-.17,0,.14,'gold'),(-.32,-.17,.64,'bronze'),
                    (-1.18,-.32,.43,'flame'),(-1.31,-1.18,.5,'bronze'),
                    (-1.46,-1.31,.17,'gold')]:
        m = rod((x,y+a,z),(x,y+b,z),r)
        if r==.64:
            for d,v in ((0,x),(2,z)):
                top = m.vertices[:,1]>y-.23
                m.vertices[top,d] = v+.34*(m.vertices[top,d]-v)
        yield c,m
    for i in range(6):
        u,v = x+.44*cos(i*pi/3),z+.44*sin(i*pi/3)
        yield 'bronze',block(u-.04,u+.04,y-1.18,y-.32,v-.04,v+.04)


def tree(length):
    yield from balance()
    for x in (-4,4):
        for role,m in balance(2.2,1.6):
            yield role,m.apply_transform(rotation_matrix(pi/2,[0,1,0])).apply_translation((x,-1.6,0))
        for z in (-1.7,1.7):
            for role,m in lamp(x,z,length):
                yield role,m.apply_translation((0,-1.6,0))


def roof(h,r):
    """Long curved gable with kicked corners and gilded ridge horns."""
    def skin(x,z):
        return h+1+4*(1-abs(x)/r)**2+1.3*(z/25)**8*(x/r)**2
    for s in (-1,1):
        for i in range(14):
            a,b = sorted((s*r*i/14,s*r*(i+1)/14))
            for z in range(-25,25):
                yield slope('kawara' if i<13 else 'gold',a,b,z,z+1,skin,.16)
            for z in range(-24,25,2):
                yield slope('rafter',a,b,z-.09,z+.09,lambda x,z:skin(x,z)-.28,.28)
        for z in (-25,25):
            yield 'gold',rod((0,h+5.5,z),(s*1.4,h+7,z),.17)
    yield 'ridge',block(-.34,.34,h+5.1,h+5.62,-25,25)


def hall(n):
    h = 12+3*n
    for j in range(-24,24):
        yield 'board',block(-8,8,-.36,0,j,j+1)
    for z in range(-20,21,5):
        for s in (-1,1):
            x = 7*s
            yield 'ishi',block(x-.73,x+.73,0,.48,z-.73,z+.73)
            yield 'red',block(x-.42,x+.42,.48,h-.6,z-.42,z+.42)
            for i in range(4):
                w = .52+i*.28
                yield 'jade' if i%2 else 'red',block(x-w,x+w,h-.6+.15*i,h-.45+.15*i,z-.5,z+.5)
        yield 'tie',block(-8,8,h,h+.72,z-.45,z+.45)
        for role,m in tree(1.3+(.7*n)+abs(z)/10):
            yield role,m.apply_translation((0,h-2,z))
    for k in range(n+1):
        y,r = h+4*k,9.9-k*1.45
        yield from roof(y,r)
        for s in (-1,1):
            x = s*(r-2.9)
            yield 'plate',block(x-.3,x+.3,y+.72,y+1+4*(2.9/r)**2-.28,-24,24)
            if k<n:
                for z in range(-20,21,5):
                    yield 'red',block(x-.28,x+.28,y+1+4*(2.9/r)**2+.16,y+4.72,z-.28,z+.28)
                yield "plate",block(min(x,x-1.45*s)-.32,max(x,x-1.45*s)+.32,y+4.4,y+4.72,-22,22)


def members():
    for i in range(-3,4):
        n = 3-abs(i)
        for role,m in hall(n):
            yield role,m.apply_translation((20*i,2*n,4*n))
        for j in range(8*n+1):
            z = 4*n-24.42-(8*n-j)*.42
            yield 'tread',block(20*i-6,20*i+6,-.4,2*n-(8*n-j)*.25,z,z+.42)
        for x in range(-7,8,2):
            for z in range(-23,24,2):
                yield 'leg',block(20*i+x-.21,20*i+x+.21,-1,2*n-.36,4*n+z-.21,4*n+z+.21)
