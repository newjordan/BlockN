"""Imagined Gassan winter haiden: three snow tunnels enter a transverse nave."""
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock, brace


def bent(width, tie):
    """Fork and ridge both bored on a bias; upper wall falls twice as fast."""
    h = tie+.8*width
    levels = [h,h+.28,h+.52,h+.72]
    def dress(m):
        v = m.vertices
        for i in (1,2):
            mask = v[:,1]==levels[i]
            v[mask,1] -= i*.08*v[mask,0]
        return m
    yield 'fork',dress(cut_stock([-.62,-.32,.32,.62],[tie,*levels],[-.4,-.12,.12,.4],
                                 lambda i,j,k: not j or (i!=1 and (j,k)!=(2,1))))
    yield 'mune',dress(cut_stock([-.32,.32],[*levels[:-1],h+1],[-2,-.12,.12,2],
                                 lambda i,j,k: (j,k)!=(1,1)))
    yield 'kusabi',dress(block(-.94,.94,h+.28,h+.52,-.12,.12))
    yield 'tie',block(-width+.5,width-.5,tie-.6,tie,-.38,.38)
    for s in (-1,1):
        x = s*(width-2)
        yield 'ishi',block(x-.68,x+.68,0,.48,-.65,.65)
        yield 'hashira',block(x-.37,x+.37,.48,tie-1.5,-.37,.37)
        for j in range(3):
            r = .48+j*.32
            yield 'tokyo',block(x-r,x+r,tie-1.5+.3*j,tie-1.2+.3*j,-.42,.42)
        yield 'brace',brace(s*(width-2.5),tie,0,s*(3.01-width),.8*(width-3))
        yield 'stud',block(x-.2,x+.2,tie,tie+2.28,-.2,.2)


def hall(width,length,tie):
    def roof(x,z):
        return tie+1+.8*(width-abs(x))
    for z in range(2,length,4):
        yield from place(bent(width,tie),0,z)
    for i in range(4*width):
        x = -width+i*.5
        yield 'board',block(x,x+.5,-.24,0,0,length)
    for s in (-1,1):
        x = s*(width-2)
        p = block(x-.23,x+.23,tie+2.28,tie+2.6,0,length)
        top = p.vertices[:,1]>tie+2.4
        p.vertices[top,1] = roof(p.vertices[top,0],0)
        yield "purlin",p
        for j in range(length*2):
            z = j*.5
            a,b = sorted((0,s*width))
            yield slope('taruki',a,b,z,z+.22,roof,.22)
            for i in range(width*2):
                a,b = sorted((s*i*.5,s*(i+1)*.5))
                yield slope('bark' if (i+j)%3 else 'cedar',a,b,z,z+.5,
                            lambda x,z:roof(x,z)+.22,.12)
                if i>1 and (i<2*width-2 or (j*17+i)%7<4):
                    yield slope('snow' if (i+j)%5 else 'ice',a,b,z,z+.5,
                                lambda x,z:roof(x,z)+.34,.17)
        for j in range(5):
            r = .54-.066*j
            if s==1:
                yield 'ridge',block(-r,r,roof(0,0)+.34+j*.22,roof(0,0)+.56+j*.22,-.6,length+.6)
        for z in (0,length):
            a,b = sorted((0,s*width))
            yield slope('fascia',a,b,z-.12,z+.12,lambda x,z:roof(x,z)-.32,.72)
        for j in range(2,length-2,4):
            if width==12 and s==-1 and j in (10,14,26,30,42,46):
                continue
            for k in range(14):
                z = j+.375+k*.232
                yield 'renji',block(x-.08,x+.08,0,tie-1.5,z,z+.08)
            for y in (.55,1.6,tie-2):
                yield 'nuki',block(x-.18,x+.18,y,y+.18,j+.37,j+3.63)
            if width==6:
                yield 'plaster',block(x+s*.24-.04,x+s*.24+.04,0,tie-1.5,j+.37,j+3.63)


def members():
    yield 'bank',block(-32,32,-3,-.24,-30,14)
    yield from place(hall(12,60,10),30,0,1)
    for x in (-16,0,16):
        yield from place(hall(6,28,5),x,-40)
        yield 'bank',block(x-6,x+6,-3,-.24,-40,-30)
        for j in range(15):
            yield 'tread',block(x-4,x+4,-3,-.2*j,-40-.45*(j+1),-40-.45*j)
        for s in (-1,1):
            for j in range(7):
                z = -38+j*4
                a = x+s*3
                yield 'cord',block(a-.03,a+.03,3.4,4.4,z-.03,z+.03)
                yield 'lamp',block(a-.31,a+.31,2.5,3.4,z-.31,z+.31)
                for k in range(6):
                    yield 'rim',block(a-.33,a+.33,2.5+k*.17,2.55+k*.17,z-.33,z+.33)
