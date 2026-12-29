"""Astigarraga Dolare — speculative Basque gravity press nave, loaded position. Y up, m."""
from math import pi
from .kigumi import block
from .woolhall import cut_stock, brace
from .garan import slope
from .hida_school import sector


def capture(taper=.07):
    """Opposed transverse keys: level bearing faces, raked outer mortise beds."""
    if not 0 <= taper <= .12:
        raise ValueError('key taper')
    z = [-1.35,-.75,.75,1.35]
    x = [-10.55,-9.45]
    def rake(m):
        _,y,w = m.vertices.T
        for h in (4.5,7.5):
            mask = y==h
            y[mask] += taper*w[mask]
        return m
    yield 'fork',rake(cut_stock([-11,*x,-9],[0,4,4.5,5,7,7.5,9],z,
        lambda i,j,k: not (j and k==1 or i==1 and j in (2,4))))
    yield 'lever',block(-12,12,5,7,-.75,.75)
    for y in (4.5,7):
        yield 'key',rake(cut_stock(x,[y,y+.5],[-2,*z,2],lambda *p: True))


def press():
    yield from capture()
    yield 'bed',block(-8,-2,0,1,-2.4,2.4)
    for i in range(10):
        y = 1+.32*i
        yield 'pomace',block(-7,-3,y,y+.22,-1.8,1.8)
        for j in range(12):
            z = -1.8+.3*j
            yield 'lath',block(-7.2,-2.8,y+.22,y+.32,z,z+.3)
    yield 'platen',block(-7.4,-2.6,4.2,5,-2,2)
    yield 'ishi',block(8,12,.9,3,-1.9,1.9)
    for x in (8.7,11.3):
        yield 'iron',block(x-.15,x+.15,.6,.9,-2.2,2.2)
        yield 'iron',block(x-.15,x+.15,7,7.3,-2.2,2.2)
        for z in (-2.05,2.05):
            yield 'iron',block(x-.15,x+.15,.9,7,z-.15,z+.15)


def tun():
    for i in range(32):
        a,b = i*pi/16,(i+1)*pi/16
        yield 'stave',sector(1.78,2,0,5,a,b)
        for y in (.3,1.6,3.2,4.5):
            yield 'iron',sector(2,2.1,y,.2,a,b)


def roof(x,z):
    return 30-.7*abs(x)


def aisle(x,z):
    return 14-.5*(abs(x)-14)


def members():
    yield 'ground',block(-30,30,-1,-.3,-56,56)
    for j in range(-100,100):
        z = j*.5
        yield 'board',block(-24,24,-.3,0,z,z+.5)
        yield 'ridge',block(-.24,.24,30,30.46,z,z+.5)
        for s in (-1,1):
            for start,end,line in ((0,16,roof),(14.4,24,aisle)):
                n = round((end-start)*2)
                step = (end-start)/n
                for i in range(n):
                    a,b = sorted((s*(start+i*step),s*(start+(i+1)*step)))
                    yield slope('kawara',a,b,z,z+.5,line,.18)
                if j%2==0:
                    a,b = sorted((s*start,s*end))
                    yield slope('rafter',a,b,z,z+.23,lambda x,w:line(x,w)-.5,.5)
            if -96<=j<96:
                x = s*14
                if j%12:
                    for k in range(8):
                        y = 14.1+k*.6
                        yield ('glass' if 1<=k<=6 else 'plaster'),block(x-.09,x+.09,y,y+.6,z,z+.5)
                yield 'sill',block(x-.25,x+.25,13.8,14.1,z,z+.5)
                yield "plate",block(x-.4,x+.4,19.42,19.7,z,z+.5)
                u = 22*s
                yield "plate",block(u-.3,u+.3,9.35,9.5,z,z+.5)
    for z in range(-48,49,6):
        yield 'tie',block(-14.4,14.4,18.9,19.42,z-.38,z+.38)
        yield 'king',block(-.3,.3,19.42,29.29,z-.24,z+.24)
        for s in (-1,1):
            x = 14*s
            yield 'mast',block(x-.4,x+.4,0,18.9,z-.4,z+.4)
            u = 22*s
            yield 'mast',block(u-.3,u+.3,0,9.35,z-.3,z+.3)
            a,b = sorted((14.4*s,22.3*s))
            yield 'tie',block(a,b,8.8,9.35,z-.28,z+.28)
            for j in range(5):
                yield 'brace',brace(13.49*s,13+j,z,s*(j-6.5),5.9-j)
            yield 'brace',brace(.41*s,19.42,z,6.59*s,5.08)
    for z in range(-45,46,6):
        for role,m in press():
            yield role,m.apply_translation([0,0,z])
        for x in (-18,18):
            for role,m in tun():
                yield role,m.apply_translation([x,0,z])
