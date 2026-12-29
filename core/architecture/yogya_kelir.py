"""Kelir — imagined Yogyakarta royal shadow theatre, metres, Y up."""
from itertools import product
from .kigumi import block
from .garan import place
from .woolhall import cut_stock
from .surakarta_gong import roof, rod


def crown(pin=.16):
    """Two continuous girts per direction threaded over four stepped tenons.

    Lower locks enter from the audience side, upper locks from the wings.
    """
    if not 0 < pin < .32:
        raise ValueError('pin width')
    p = pin/2
    neck = [-.22,-p,p,.22]
    edge = [-.42,*neck,.42]
    levels = [0,.32-p,.32+p,.64,.96-p,.96+p,1.28]
    def span(r):
        return [-r-1.2,*[u+v for u in (-r,r) for v in neck],r+1.2]
    for x,z in product((-8,8),(-6,6)):
        post = cut_stock(edge,[-1,*levels],edge,lambda i,j,k: not j or
            (0<i<4 and 0<k<4 and not (j==2 and i==2 or j==5 and k==2)))
        yield 'neck',post.apply_translation([x,0,z])
        shaft = [-.68,-.42,-.22,.22,.42,.68]
        yield 'front',cut_stock([-p,p],levels[1:3],shaft,lambda *_:True).apply_translation([x,0,z])
        yield 'side',cut_stock(shaft,levels[4:6],[-p,p],lambda *_:True).apply_translation([x,0,z])
    def timber(i,j,k):
        return not (i in (1,2,3,5,6,7) and 0<k<4 or j==1 and i in (2,6))
    for s in (-1,1):
        yield 'anjang',cut_stock(span(8),levels[:4],edge,timber).apply_translation([0,0,s*6])
        yield 'cross',cut_stock(edge,levels[3:],span(6),lambda i,j,k: timber(k,j,i)).apply_translation([s*8,0,0])


def border(a,b,y,h,role):
    for s in (-1,1):
        yield role,block(-a-.4,a+.4,y,y+h,s*b-.4,s*b+.4)
        yield role,block(s*a-.4,s*a+.4,y,y+h,-b+.4,b-.4)


def ceiling():
    # Paired expanding and contracting frames spring from one bridging course.
    yield from border(8,6,15.28,.32,'gold')
    for i in range(10):
        y = 15.6+i*.34
        for s in (-1,1):
            a = 8+s*(.42+i*.17)
            yield from border(a,a-2,y,.34,('jade','red','gold')[i%3])
        for s in (-1,1):
            for j in range(-16,17):
                x = j*.3
                z = s*(5.18-i*.17)
                yield 'flower',block(x-.08,x+.08,y+.05,y+.27,z-.07,z+.07)
    for i in range(-10,10):
        for j in range(-6,6):
            x,z = i*.58,j*.63
            yield 'jade',block(x,x+.58,19,19.2,z,z+.63)
            yield 'gold',block(x+.1,x+.48,18.91,19,z+.1,z+.53)


def theatre():
    yield 'kelir',block(-12,12,1,8,0,.08)
    for y in (.8,8):
        yield 'red',block(-12.6,12.6,y,y+.2,-.16,.16)
    for s in (-1,1):
        yield 'jade',block(s*12.3-.25,s*12.3+.25,0,9,-.25,.25)
        for j in range(60):
            x = s*(.1+j*.2)
            yield 'gold',block(x-.08,x+.08,7.55+.2*(j%2),8,-.11,0)
        for i in range(6):
            x = s*(1+i*1.86)
            y = 3.3+.38*(i%3)
            yield 'stick',block(x-.04,x+.04,0,y,-.18,-.1)
            for j in range(20):
                w = .53-.018*j
                yield 'shadow',block(x-w,x+w,y-2+j*.1,y-1.9+j*.1,-.2,-.11)
            yield 'shadow',block(x-.29,x+.29,y,y+.63,-.2,-.11)
            for j in range(9):
                yield 'shadow',block(x-.3+.034*j,x+.3-.034*j,y+.63+j*.11,y+.74+j*.11,-.2,-.11)
            for t in (-1,1):
                elbow = (x+t*.65,y-.96,-.23)
                yield 'shadow',rod((x,y-.26,-.23),elbow,.1)
                yield 'shadow',rod(elbow,(x+t*.85,y-.6+t*.42,-.23),.08)
    for i in range(-14,14):
        for j in range(14):
            x,z = 1.8*i,-9-j*1.3
            yield 'mat',block(x,x+1.72,0,.07,z,z+1.16)
            for k in range(10):
                yield 'weft',block(x,x+1.72,.07,.08,z+.11*k,z+.11*k+.04)


def members():
    yield 'ishi',block(-33,33,-2,-.2,-31,31)
    for i in range(240):
        yield 'board',block(-32,32,-.2,0,i*.25-30,i*.25-29.75)
    for x,z in product((-8,8),(-6,6)):
        yield 'pad',block(x-.8,x+.8,0,.85,z-.8,z+.8)
        yield 'saka',block(x-.42,x+.42,.85,13,z-.42,z+.42)
        yield 'strut',rod((x*1.25,19,z*4/3),(x*.5,32,0),.4)
    for role,m in crown():
        yield role,m.apply_translation([0,14,0])
    yield from ceiling()
    yield from theatre()
    for turn in range(4):
        side = turn%2
        for a,b,h,c,d,k in [(32,30,7,20,18,11),(20,18,11,10,8,19),(10,8,19,4,.22,32)]:
            if side:
                a,b,c,d = b,a,d,c
            yield from place(roof(a,b,h,c,d,k,True),0,0,turn)
            if k==32:
                continue
            y = h+2*(k-h)/(b-d)
            for x in range(2-a,a-2,4):
                yield from place([('post',block(x-.26,x+.26,0,y-.38,1.74-b,2.26-b)),
                                  ('rail',block(x,min(a-2,x+4),y-.38,y,1.72-b,2.28-b)),
                                  ('brace',rod((x,y-2,2-b),(x+1.65,y-.38,2-b),.15))],0,0,turn)
    yield 'ridge',block(-4.6,4.6,31.95,32.6,-.33,.33)
    for s in (-1,1):
        for j in range(10):
            yield 'gold',rod((s*(4+j*.22),32.5+j*j*.03,0),(s*(4.22+j*.22),32.5+(j+1)**2*.03,0),.22)
