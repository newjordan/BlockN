"""Motława waterfront study: three half-timbered granaries, metres Y-up."""
from itertools import product
from .bonsho import rod
from .garan import slope
from .kigumi import block
from .woolhall import brace, cut_stock


def course():
    """Opposite half-depth housings with a square drift bore in each seat."""
    def stations(a):
        return [-a-.48,-a-.16,-a-.05,-a+.05,-a+.16,a-.16,a-.05,a+.05,a+.16,a+.48]
    for s in (-1,1):
        yield 'saddle',cut_stock(stations(3),[0,.18,.36],[4*s+d for d in (-.16,-.05,.05,.16)],
            lambda i,j,k: not (j and i in (1,2,3,5,6,7) or i in (2,6) and k==1))
        yield 'return',cut_stock([3*s+d for d in (-.16,-.05,.05,.16)],[0,.18,.36],stations(4),
            lambda i,j,k: not (not j and k in (1,2,3,5,6,7) or k in (2,6) and i==1))


def bin_frame():
    for role,m in course():
        for i in range(7):
            yield role,m.copy().apply_translation([0,i*.36,0])
    for x,z in product((-3,3),(-4,4)):
        yield 'drift',block(x-.05,x+.05,0,2.69,z-.05,z+.05)
    yield 'grain',block(-2.84,2.84,0,2.1,-3.84,3.84)


def wall(width,front):
    for x in range(-width,width+1,3):
        yield 'oak',block(x-.15,x+.15,0,3.5,-.15,.15)
        if x==width:
            continue
        if front and x in (-3,0):
            for k in range(9):
                a = x+.15+.3*k
                yield 'door',block(a,a+.29,0,2.85,-.11,.11)
            yield 'lintel',block(x+.15,x+2.85,2.85,3.5,-.14,.14)
        else:
            yield 'plaster',block(x+.15,x+2.85,0,3.5,-.06,.06)
            for s in (-1,1):
                yield 'brace',brace(x+1.5-s*1.24,0,-.18,s*2.48,3.5)
    yield 'belt',block(-width-.16,width+.16,3.5,4,-.18,.18)


def storey():
    for s in (-1,1):
        for role,m in wall(9,s<0):
            yield role,m.apply_translation([0,0,15*s])
        for role,m in wall(15,False):
            if role=='oak' and abs(m.centroid[0])>14:
                continue
            yield role,m.apply_transform([[0,0,s,9*s],[0,1,0,0],[-s,0,0,0],[0,0,0,1]])
    for x in (-4.5,4.5):
        for z in (-10,0,10):
            for role,m in bin_frame():
                yield role,m.apply_translation([x,0,z])
    for z in range(-10,11,5):
        yield 'mast',block(-.25,.25,0,3.5,z-.25,z+.25)
    for z in range(-14,15):
        yield 'joist',block(-8.82,8.82,3.5,3.84,z-.14,z+.14)
    for i in range(72):
        x = -8.82+.245*i
        yield 'board',block(x,x+.245,3.84,4,-14.82,14.82)


def loft():
    def pitch(x,z):
        return 13-1.32*abs(x)
    for s in (-1,1):
        for i in range(24):
            a,b = sorted((s*.4*i,s*.4*(i+1)))
            yield slope('batten',a,b,-16,16,pitch,.2)
            for k in range(96):
                z = k/3-16
                yield slope('kawara',a,b,z,z+1/3,lambda x,z:pitch(x,z)+.2,.14+.04*(k%2))
            for z in (-15,15):
                m = block(a,b,0,1,z-.09,z+.09)
                m.vertices[:,1] *= pitch(m.vertices[:,0],z)
                yield 'oak' if i%5==0 else 'plaster',m
        for z in range(-14,15,2):
            a,b = sorted((0,9*s))
            yield slope('rafter',a,b,z-.15,z+.15,lambda x,z:pitch(x,z)-.45,.45)
            for u in (6*s,9*s):
                m = block(u-.17,u+.17,0,1,z-.15,z+.15)
                m.vertices[:,1] *= pitch(m.vertices[:,0],z)-.45
                yield "queen",m
        x = 1.2*s
        yield 'boom',block(x-.2,x+.2,5,5.5,-21,-12)
        yield 'knee',rod([x,.4,-15],[x,5,-19],.18)
        yield 'jack',block(x-.2,x+.2,0,5,-12.4,-12)
        yield 'rope',rod([x,-12,-20],[x,5,-20],.055)
    yield 'ridge',block(-.23,.23,13.25,13.75,-16.3,16.3)
    yield 'crosshead',block(-1.46,1.46,5.5,5.86,-20.25,-19.75)
    yield 'sling',block(-1.45,1.45,-12.25,-12,-20.8,-19.2)
    for x in (-.8,0,.8):
        yield 'sack',rod([x,-12,-20],[x,-10.9,-20],.38)


def members():
    yield 'water',block(-34,34,-2.5,-2,-29,-16)
    yield 'ishi',block(-32,32,-2.5,0,-16,17)
    for x in range(-31,32):
        yield 'pile',block(x-.22,x+.22,-2.5,-.25,-23.3,-22.8)
        yield 'board',block(x-.5,x+.5,-.25,0,-24,-16)
        yield 'beam',block(x-.23,x+.23,-.58,-.25,-22.8,-16)
    frame = list(storey())
    for x,n in ((-20,4),(0,6),(20,4)):
        for i in range(n):
            for role,m in frame:
                yield role,m.copy().apply_translation([x,i*4,0])
        for role,m in loft():
            yield role,m.apply_translation([x,4*n,0])
