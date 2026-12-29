"""Fukagawa Hane: speculative Edo freight reach with three opening crossings (Y up)."""
import numpy as np
from .garan import slope
from .hakama_shoro import rod
from .kigumi import block
from .maramures_valtoare import saddle

PIVOTS = [(13*s,5,z) for z in (-28,0,28) for s in (-1,1)]


def housing(taper=.035):
    """Ream both mortises and matching hinoki keys wider toward the driving head."""
    if not 0 < taper <= .06:
        raise ValueError('key slope')
    for role,m in saddle():
        x,y,z = m.vertices.T
        for d in (-1,1):
            for sign in (-1,1):
                mask = abs(x-d-sign*.1)<1e-8
                x[mask] += sign*taper*y[mask]
        yield role,m


def leaf(s):
    yield 'axle',rod((0,0,-4.5),(0,0,4.5),.45)
    def plank(a,b,y,h,z,w):
        return block(*sorted((s*a,s*b)),y,y+h,z,z+w)
    for z in (-2.7,-.9,.9,2.7):
        yield 'girder',plank(.45,12.9,-.45,.9,z-.17,.34)
        yield 'collar',rod((0,0,z-.18),(0,0,z+.18),.67)
    yield "deck",plank(-.94,0,.10,.21,-2.58,5.16)
    yield "deck",plank(-.70,0,.31,.38,-2.58,5.16)
    for j in range(54):
        yield 'deck',plank(j*.24,j*.24+.238,.45,.24,-3.25,6.5)
    for z in (-3,3):
        for j in range(9):
            x = .45+j*1.5
            yield 'red',plank(x-.09,x+.09,.69,1.35,z-.09,.18)
            yield 'gold',plank(x-.1,x+.1,2.2,.16,z-.1,.2)
            if j<8:
                yield 'diamond',rod((s*(x+.09),.78,z),(s*(x+1.41),1.96,z),.07)
        yield 'red',plank(.15,12.8,2.04,.16,z-.11,.22)


def lighter():
    yield 'keel',block(-3,3,-.6,.4,-8,8)
    for s in (-1,1):
        for j in range(6):
            y = .4+j*.25
            yield 'strake',block(3*s-.1,3*s+.1,y,y+.245,-8,8)
            yield 'strake',block(-2.9,2.9,y,y+.245,8*s-.1,8*s+.1)
    for x in (-1.8,0,1.8):
        for j in range(9):
            z = (j-4)*1.7
            for k in range(3+(4-abs(j-4))):
                y = .4+k*1.35
                yield 'bale',block(x-.81,x+.81,y,y+1.35,z-.78,z+.78)
                for d in (-.45,.45):
                    yield 'cord',block(x+d-.04,x+d+.04,y,y+1.36,z-.8,z+.8)


def exchange():
    def roof(x,z):
        return 22-.95*abs(x)+.035*x*x+.018*np.maximum(0,abs(z)-15)**2
    for j in range(64):
        x = -8+j*.25
        yield 'board',block(x,x+.247,3.8,4,-18,18)
    for z in range(-18,19,3):
        yield 'sill',block(-8,8,3.3,3.8,z-.2,z+.2)
        yield 'nuki',block(-8,8,16,16.5,z-.23,z+.23)
        yield 'king',block(-.22,.22,16.5,22,z-.22,z+.22)
        for s in (-1,1):
            x = 7*s
            yield 'pad',block(x-.6,x+.6,3,3.3,z-.6,z+.6)
            yield 'shinbashira',block(x-.32,x+.32,4,16,z-.32,z+.32)
            yield 'brace',rod((x,12,z),(3*s,16,z),.2)
            seat = block(x-.25,x+.25,16.5,18,z-.17,z+.17)
            u,v,w = seat.vertices.T
            v[v==18] = roof(u[v==18],w[v==18])
            yield 'seat',seat
            yield slope('rafter' ,*sorted((0,10*s)),z-.17,z+.17,roof,.38)
            for h in (7,11,15):
                yield 'rack',block(*sorted((2*s,7*s)),h,h+.25,z-.15,z+.15)
                yield 'post',block(s*2-.12,s*2+.12,h-3 if h==7 else h-3.75,h,z-.12,z+.12)
    for s in (-1,1):
        for j in range(40):
            a,b = sorted((s*j*.25,s*(j+1)*.25))
            yield slope('lath',a,b,-20,20,lambda x,z:roof(x,z)+.38,.1)
            for k in range(100):
                z = -20+.4*k
                yield slope('kawara',a,b,z,z+.397,lambda x,z:roof(x,z)+.48,.15+.05*(j%2))
        for h in (7,11,15):
            for j in range(16):
                x = s*(2.25+j*.29)
                yield 'cedar',block(x-.14,x+.14,h+.25,h+.5,-18,18)
                for k in range(11):
                    z = -16.5+3*k
                    for i in range(6):
                        y = h+.5+i*.33
                        yield 'timber' if (j+k+i)%4 else 'gold',block(x-.13,x+.13,y,y+.33,z-1.3,z+1.3)
    yield 'ridge',block(-.24,.24,22.68,23.32,-20,20)


def members():
    yield 'water',block(-16,16,-2,0,-62,62)
    for s in (-1,1):
        yield 'quay',block(*sorted((16*s,40*s)),-2,3,-62,62)
        for z in (-22,22):
            for role,m in exchange():
                yield role,m.apply_translation((29*s,0,z))
    for x,y,z in PIVOTS:
        for d in (-4,4):
            for role,m in housing():
                yield role,m.apply_translation((x,y,z+d))
            yield 'sill',block(x-1.8,x+1.8,3.6,4.06,z+d-.6,z+d+.6)
            for a in (-1,1):
                yield 'pile',block(x+a-.35,x+a+.35,-2,3.6,z+d-.35,z+d+.35)
        # Narrow heel landing clears the descending rail ends outside its edges.
        yield 'landing',block(*sorted((13.99*x/13,15.5*x/13)),5.42,5.69,z-2.6,z+2.6)
        for d in (-2,2):
            yield 'pile',block(*sorted((14*x/13,14.6*x/13)),-2,5.42,z+d-.3,z+d+.3)
        for j in range(10):
            a = 15.5+.48*j
            yield 'tread',block(*sorted((a*x/13,(a+.48)*x/13)),2.9,5.69-.269*j,z-3,z+3)
        for role,m in leaf(-x/13):
            yield role,m.apply_translation((x,y,z))
    for role,m in lighter():
        yield role,m.apply_translation((0,0,-51))
