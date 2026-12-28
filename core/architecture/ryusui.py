"""Ryūsui: five-stage cedar waterway on a descending circular alignment (Y up)."""
import numpy as np
from .kigumi import block, solid, _U, _V, _W

RADIUS = 92
FACETS = 41
BED = 42 - 2.5*np.cos(np.pi/(2*FACETS))


def sweep(stock):
    # Chainage x, inward offset z. Keep the granite soles on the datum plane.
    for role,m in stock:
        x,y,z = m.vertices.T.copy()
        m.vertices[:] = np.column_stack(((RADIUS-z)*np.sin(x/RADIUS),
                                         y-.015*x*np.minimum(y/8,1),
                                         RADIUS-(RADIUS-z)*np.cos(x/RADIUS)))
        yield role,m


def sector(x,width,i,outer,inner,start=0,end=1):
    # Subdivide the chord, not the angle: keys stay flush on both polygon faces.
    a,b = np.pi*(np.array([i,i+1])/FACETS-.5)
    t = start+(end-start)*_W
    r = outer+(inner-outer)*_V
    return solid(np.column_stack((x+width*_U,42-r*((1-t)*np.cos(a)+t*np.cos(b)),
                                  r*((1-t)*np.sin(a)+t*np.sin(b)))))


def collar(x):
    for i in range(FACETS):
        if i in (7,33):
            flank = .24+.15*_U
            for role,a,b in [('jaw',0,flank),('drive',flank,1-flank),('jaw',1-flank,1)]:
                yield role,sector(x-.24,.48,i,2.5,2.18,a,b)
        else:
            yield 'hoop',sector(x-.24,.48,i,2.5,2.18)


def channel():
    for i in range(-80,80):
        x = 1.2*i
        for j in range(FACETS):
            yield 'stave',sector(x,1.2,j,2.18,2)
        yield from collar(x+.6)
        yield 'sleeper',block(x+.36,x+.84,BED-.36,BED,-4.6,4.6)
        for s in (-1,1):
            for offset in (2.84,3.96):
                z = offset*s
                yield "ledger",block(x-.36 if i>-80 else x,x+.36,BED-.2,BED,z-.09,z+.09)
                if i==79:
                    yield "ledger",block(x+.84,x+1.2,BED-.2,BED,z-.09,z+.09)
            for j in range(5):
                z = (2.78+.32*j)*s
                for k in range(4):
                    a = x+.3*k
                    yield 'walk',block(a,a+.3,BED,BED+.14,z-.16,z+.16)
            z = 4.28*s
            yield 'picket',block(x+.53,x+.67,BED+.14,BED+1.3,z-.07,z+.07)
            yield 'rail',block(x,x+1.2,BED+1.3,BED+1.46,z-.1,z+.1)


def frame():
    for x in range(-96,97,6):
        yield 'ishi',block(x-1,x+1,0,1,-8,8)
        for tier in range(5):
            y = 1+7.5*tier
            d = 7-tier
            yield 'cap',block(x-.46,x+.46,y+6.9,y+7.5,-d-1.6,d+1.6)
            for s in (-1,1):
                z = s*d
                yield 'mast',block(x-.34,x+.34,y,y+6.9,z-.34,z+.34)
                knee = block(x-.2,x+.2,y+3,y+3.48,-d+.34,-d+2.8)
                knee.vertices[:,1] += 3.42*_W
                if s>0:
                    knee.vertices[:,2] *= -1
                    knee.invert()
                yield 'knee',knee
                if x==96:
                    continue
                for k in (-1,1):
                    u = z+.46*k
                    m = block(x,x+6,y+.12,y+.46,u-.12,u+.12)
                    m.vertices[:,1] += 6.32*(.5+k*(_U-.5))
                    yield 'brace',m
                yield 'tie',block(x+.34,x+5.66,y+6.4,y+6.9,z-.24,z+.24)
        if x<96:
            for z in (-4,-1,0,1,4):
                yield 'stringer',block(x,x+6,38.5,BED-.36,z-.21,z+.21)


def members():
    yield from sweep(frame())
    yield from sweep(channel())
