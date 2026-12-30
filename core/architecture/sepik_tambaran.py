"""Sepik River haus tambaran study, not a site replica. Packed rattan bands.
Y up; painted reed panels use invented geometric motifs.
"""
from .garan import place, slope
from .kigumi import block
from .stave import _round_stock as pole
from .woolhall import cut_stock


def roof(x,z):
    return 4.8+(1-abs(x)/12)*(11+14*(z/36)**4)


def frame(h,w=.1):
    """Pass the yoke across both mortises; thread two vertically closed belts per mast."""
    if not .06<=w<=.14:
        raise ValueError('rattan section')
    yield 'yoke',block(-2.3,2.3,h,h+.4,-.24,.24)
    ys = [0,h-.24-w,h-.24,h,h+.4,h+.64,h+.64+w,h+1]
    for x in (-1.5,1.5):
        xs = [x-.4,x-.23,x-.23+w,x+.23-w,x+.23,x+.4]
        yield 'mast',cut_stock(xs,ys,[-.45,-.24,.24,.45],
            lambda i,j,k:not (j==3 and k==1 or i%2 and j in (1,5)))
        for i in (1,3):
            yield 'rattan',cut_stock(xs[i:i+2],[*ys[1:3],*ys[5:7]],
                [-.45-w,-.45,.45,.45+w],lambda a,b,c:b!=1 or c!=1)


def facade(s):
    z = s*36
    for i in range(-36,36):
        x = (i+.5)*.3
        top = roof(abs(x)+.15,z)-.42
        base = 7 if abs(x)<1.2 else 4
        yield 'bark',block(x-.149,x+.149,base,top,z-.08,z+.08)
        for j in range(int((top-4)/.45)):
            y = 4+j*.45
            if y<base:
                continue
            u = abs(x)/.3
            d = abs((u+6)%12-6)+abs((j+7)%14-7)
            tint = ('lime','coal','rust','rust','lime','coal','ochre','coal','rust','lime','coal','rust','ochre')[int(d)]
            yield tint,block(x-.146,x+.146,y,y+.44,z+s*.11-.03,z+s*.11+.03)
    for side in (-1,1):
        yield 'barge',pole((0,roof(0,z)+.45,z+s*.22),(12*side,5.25,z+s*.22),.2)
        yield 'stringer',pole((side,0,s*42),(side,4,z),.14)
    for i in range(16):
        yield 'tread',block(-1.1,1.1,i*.25,(i+1)*.25,s*(42-.375*i)-.1875,s*(42-.375*i)+.1875)
    for i in range(9):
        y = roof(0,z)+.45+i*.36
        yield ('rust','coal','lime')[i%3],pole((0,y,z+s*(.22+i*.24)),(0,y+.36,z+s*(.46+i*.24)),.32-.025*i)


def members():
    yield 'bank',block(-28,28,-1,0,-46,46)
    for z in range(-36,37,4):
        h = roof(2,z)-1.8
        yield from place(frame(h),0,z)
        yield "pile",pole((0,0,z),(0,3.3,z),.34)
        yield 'stool',block(-.29,.29,h+.4,roof(0,z)-.95,z-.23,z+.23)
        for s in (-1,1):
            for x in (5,10):
                yield 'pile',pole((s*x,0,z),(s*x,3.3,z),.29)
            yield 'knee',pole((s*10,.7,z),(s*6,3.3,z),.17)
            yield 'post',pole((s*10,4,z),(s*10,roof(10,z)-.75,z),.18)
            yield 'strut',pole((s*1.9,h,z),(s*5.6,roof(5.6,z)-.75,z),.14)
            for a,b in ((0,1.1),(1.9,10.8)):
                yield 'joist',block(*sorted((s*a,s*b)),3.3,3.8,z-.22,z+.22)
            for i in range(16):
                y = 4.4+.65*i
                if y+.29 > h-.34:
                    break
                yield 'carving',pole((s*1.5,y,z-.45),(s*1.5,y+.29,z-.45),.23 if i%2 else .32)
    for z in range(-36,36):
        yield slope('ridge',-.29,.29,z,z+1,lambda x,t:roof(0,t)-.95,.55)
        for s in (-1,1):
            for i in range(36):
                x = s*(i+.5)*.3
                a,b = z,z+1
                if 1.1<abs(x)<1.9:
                    a += .45 if z%4==0 else 0
                    b -= .45 if z%4==3 else 0
                yield 'board',block(x-.149,x+.149,3.8,4,a,b)
            for x in (5.6,10):
                yield slope('plate',s*x-.15,s*x+.15,z,z+1,lambda x,t:roof(x,t)-.75,.35)
            yield slope('rafter',*sorted((0,s*12)),z-.09,z+.09,lambda x,t:roof(x,t)-.4,.4)
            for i in range(48):
                ends = sorted((s*i/4,s*(i+1)/4))
                if i%3==1:
                    yield slope('lath',*ends,z,z+1,roof,.12)
                yield slope(('sago','leaf','straw')[(i+z*z+i*z)%3],*ends,z,z+1,
                            lambda x,t:roof(x,t)+.12,.45-.003*i)
            for i in range(5):
                x = 9.8*s
                yield 'reed',block(x-.06,x+.06,4,roof(10,z)-.75,z+i*.2,z+i*.2+.18)
    for s in (-1,1):
        yield from facade(s)
        yield slope('rafter',*sorted((0,s*12)),35.91,36.09,lambda x,t:roof(x,t)-.4,.4)
