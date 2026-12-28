"""Apurímac-inspired festival crossing; speculative paired timber anchor halls. Y up."""
from math import cosh, sin, cos, pi
from .garan import slope
from .kigumi import block
from .nishijin import line
from .woolhall import cut_stock


LANES = (-6,6)
CABLES = [(-1.8,1.65),(-1.2,0),(-.4,0),(.4,0),(1.2,0),(1.8,1.65)]


def saddle():
    """Two rebated jaws capture one bundle. Square drifts flank the throat."""
    for s in (-1,1):
        ys = sorted([0,s*.11,s*.31])
        yield 'bed' if s<0 else 'lid',cut_stock(
            [-.55,-.055,.055,.55],ys,[-.38,-.305,-.195,-.11,.11,.195,.305,.38],
            lambda i,j,k: not ((k==3 and j==(s<0)) or (i==1 and k in (1,5))))
    for z in (-.25,.25):
        yield 'drift',block(-.055,.055,-.31,.43,z-.055,z+.055)


def sag(x):
    return 72*(cosh(x/72)-cosh(1/3))


def strand(x,n):
    # Continue horizontally inside the anchor houses.
    phase = pi*x/2+2*pi*n/3
    return [x,sag(min(abs(x),24))+.05*cos(phase),.05*sin(phase)]


def crossing():
    for z,h in CABLES:
        for n in range(3):
            for i in range(-120,120):
                a,b = strand(i/4,n),strand((i+1)/4,n)
                yield ('hemp','flax','reed')[n],line(a,b,.042).apply_translation([0,h,z])
        for s in (-1,1):
            for role,m in saddle():
                yield role,m.apply_translation([24.6*s,h,z])
            if h:
                x = 24.6*s
                yield 'standard',block(x-.45,x+.45,-.31,h-.31,z-.36,z+.36)
            x = 30*s
            yield 'anchor',block(x-.32,x+.32,-2,h+(.28 if h else .31),z-.29,z+.29)
    for i in range(-96,96):
        x = i/4
        yield slope('board',x,x+.24,-1.49,1.49,lambda u,v: sag(x)+.09+(u-x)*4*(sag(x+.25)-sag(x)),.09)
        for s in (-1,1):
            a = x+.25*(i%2)
            b = x+.25*(1-i%2)
            yield 'net',line([a,sag(a)+.1,1.45*s],[b,sag(b)+1.65,1.8*s],.023)
    for s in (-1,1):
        for z in (-.8,0,.8):
            yield "joist",block(*sorted([25.15*s,32*s]),-.31,.31,z-.09,z+.09)
        for i in range(32):
            x = (24+i*.25)*s
            yield 'board',block(*sorted([x,x+.245*s]),.31,.4,-1.41,1.41)


def hall():
    for j in range(8):
        for i in range(14):
            z = (i-7)*2.4
            yield 'ishi',block(24,46,-16+j*1.95,-14.05+j*1.95,z,z+2.39)
    # Cantilevered landing bearer and raised inner floor.
    yield 'sill',block(24,32,-.4,-.31,-15,15)
    yield 'floor',block(32,46,-.4,.4,-15,15)
    for x in (26,30,34,38,42):
        base = -.31 if x<32 else .4
        for z in (-10.5,0,10.5):
            yield 'post',block(x-.36,x+.36,base,9,z-.36,z+.36)
            for s in (-1,1):
                if z*s>0:
                    continue
                yield 'knee',line([x,6.2,z],[x,9,z+2.8*s],.21)
            for j in range(4):
                w = .43+j*.11
                yield 'capital',block(x-w,x+w,8+j*.25,8.25+j*.25,z-w,z+w)
        yield 'tie',block(x-.32,x+.32,9,9.62,-11.7,11.7)
        yield 'king',block(x-.27,x+.27,9.62,21,-.27,.27)
        for s in (-1,1):
            yield 'strut',line([x,9.62,0],[x,15,6*s],.23)
            yield 'rafter',line([x,21,0],[x,7,14*s],.3)
    for s in (-1,1):
        for j in range(14):
            z = (j+.5)*s
            yield 'purlin',block(24,44,21.4-abs(z),21.7-abs(z),z-.14,z+.14)
        for i in range(88):
            x = 23+i*.25
            for j in range(32):
                a,b = sorted([s*j*.45,s*(j+1)*.45])
                yield slope('straw' if (i+j)%4 else 'rush',x,x+.249,a,b,
                            lambda u,v:21.85-abs(v),.35)
        # Stepped two-colour gable band.
        x = 34+8.42*s
        yield "frieze",block(x-.1,x+.1,9,10.42,-11,11)
        for i in range(44):
            z = -11+i*.5
            x = 34+8.61*s
            for j in range(4):
                y = 9.1+.18*(j+min(i%8,7-i%8))
                yield ('ochre','red')[j%2],block(x-.09,x+.09,y,y+.18,z,z+.5)
    yield 'ridge',block(22,46,22.2,22.7,-.32,.32)


def members():
    yield 'river',block(-24,24,-16,-15.7,-22,22)
    for s in (-1,1):
        for role,m in hall():
            yield role,m.apply_scale([s,1,1])
    span = list(crossing())
    for z in LANES:
        for role,stock in span:
            m = stock.copy()
            yield role,m.apply_translation([0,0,z])
