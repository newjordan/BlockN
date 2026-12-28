"""Balinese-inspired water court. Eleven ijuk roofs and four open balé, Y up."""
import numpy as np
from .garan import place
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def collar(y):
    """Clockwise lap chain: left end below its neighbour, right end above."""
    xs = [-1.92,-1.68,-1.52,-1.28,1.28,1.52,1.68,1.92]
    for side in range(4):
        rail = cut_stock(xs,[y,y+.3,y+.6],[-1.92,-1.68,-1.52,-1.28],
                         lambda i,j,k: (i==3 or j==int(i>3)) and
                         not (k==1 and i in (1,5)))
        yield from place([('lap',rail),('peg',block(1.52,1.68,y,y+.6,-1.68,-1.52))],0,0,side)


def roof(y, radius, closed):
    # A level bearing strip over the collar turns into a concave thatch skirt.
    n = round(radius*5)
    stops = np.linspace(1.92,radius,10)
    def patch(u,r,h):
        t = np.maximum(0,(r-1.92)/(radius-1.92))
        drop = min(2.05,(radius-1.92)*.7)*(1.5*t-.5*t*t)
        return solid(np.column_stack((u*r,y+.6+h-drop,-r)))
    for i in range(n):
        u = (i+_U)*2/n-1
        rib = u+(.5-_U)*1.25/n
        yield 'rafter',patch(rib,1.86+.06*(1-_W),.18*_V)
        for a,b in zip(stops,stops[1:]):
            r = b-(b-a)*_W
            yield 'rafter',patch(rib,r,.18*_V)
            yield ('ijuk','fibre','thatch')[(i+round(a*5))%3],patch(u,r,.18+.23*_V)
        yield 'fringe',patch(u,radius-.11*_W,.18-.34*(1-_V)-.05*(i%3)*(1-_V))
        if closed:
            r = 1.92-1.82*_W
            yield 'ijuk',patch(u,r,.41*_V+2.55*_W)
    if not closed:
        for i in range(18):
            x = (i-8.5)*.145
            yield 'screen',block(x-.04,x+.04,y+.6,y+2.95,-1.55,-1.43)
            yield 'gold',block(x-.055,x+.055,y+1.3,y+1.43,-1.61,-1.55)


def shrine(tiers):
    width = 7 if tiers>1 else 4.5
    for j in range(6):
        d = width-.18*j
        yield 'brick',block(-d,d,-.6+j*.3,-.3+j*.3,-d,d)
    for k in range(4):
        yield from place([('tread',block(-1.5,1.5,1.2,1.4,-width,-width+.9))],0,0,k)
    d = width-.9
    for j in range(50):
        yield 'board',block(-d,d,1.2,1.4,d*(j/25-1),d*((j+1)/25-1))
    foot = 1.4
    for level in range(tiers):
        y = (8 if tiers>1 else 6)+2.95*level
        radius = (8.6-.48*level if tiers>1 else 5.4)
        yield from collar(y)
        for k in range(4):
            yield from place(roof(y,radius,level==tiers-1),0,0,k)
            yield from place([('teak',block(1.34,1.86,foot,y-.24,-1.86,-1.34)),
                              ('gilt',block(1.29,1.91,y-.24,y,-1.91,-1.29))],0,0,k)
        foot = y+.6
    yield 'spire',block(-.1,.1,foot+2.55,foot+4.6,-.1,.1)
    for j in range(7):
        d = .53-.06*j
        yield 'gold',block(-d,d,foot+2.96+j*.23,foot+3.1+j*.23,-d,d)


def members():
    yield 'water',block(-25,25,-.8,0,-25,25)
    yield from shrine(11)
    for x in (-16,16):
        for z in (-12,12):
            yield from place(shrine(1),x,z)
    for k in range(4):
        def walk():
            for x in (-1.6,1.6):
                yield 'pile',block(x-.18,x+.18,-.6,.74,-7.35,-7)
            for i in range(90):
                z = -25+i*.2
                yield 'tread',block(-2,2,1,1.2,z,z+.2)
                if i%10==0:
                    for x in (-1.6,1.6):
                        yield 'pile',block(x-.18,x+.18,-.6,.74,z,z+.35)
            for x in (-1.6,1.6):
                yield 'tie',block(x-.16,x+.16,.74,1,-25,-7)
        yield from place(walk(),0,0,k)
    for s in (-1,1):
        for z in (-12,12):
            yield 'causeway',block(*sorted((2*s,11.5*s)),-.55,1.2,z-1.5,z+1.5)
        # Candi bentar: the passage faces stay plumb as the outer faces recede.
        for j in range(36):
            d = 5.8-.145*j+(.46 if j%4==0 else 0)
            h = -.6+.43*j
            yield 'ishi' if j%4==0 else 'brick',block(*sorted((2*s,(2+d)*s)),h,h+.43,
                                                       -21-d*.48,-21+d*.48)
