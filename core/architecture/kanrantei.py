"""Kanrantei-inspired tidal moon palace, Matsushima. Imagined fan wharves, Y up, m."""
import numpy as np
from .kigumi import block, mitesaki, sori
from .koya import light
from .woolhall import cut_stock


def saddle():
    """Axially driven folding wedges under a stringer in an open fork."""
    yield 'fork',cut_stock([-.44,-.22,.22,.44],[-6,-1.1,-.16],[-.36,.36],
                          lambda i,j,k: not (i==1 and j==1))
    for role,a,b in [('heel',-1.1,-.92),('toe',-.92,-.74)]:
        m = block(-.22,.22,a,b,-.56,.56)
        v = m.vertices
        seam = np.isclose(v[:,1],-.92)
        v[seam,1] += .21*v[seam,2]
        yield role,m


def spread(m,u):
    # Affine shear preserves both the bedding planes and the wedge drive axis.
    m.vertices[:,0] += u*(5-(m.vertices[:,2]+7)*.35)
    return m


def fan():
    for u in np.linspace(-1,1,7):
        yield 'spoke',spread(block(-.22,.22,-.74,-.16,-27,-7),u)
        for z in (-8,-12.5,-17,-21.5,-26):
            for role,m in saddle():
                yield role,spread(m.apply_translation([0,0,z]),u)
        if abs(u)==1:
            for j in range(41):
                z = -26.8+j*.49
                yield 'rail',spread(block(-.065,.065,0,1.12,z-.065,z+.065),u)
            for y in (.22,.86,1.12):
                yield 'rail',spread(block(-.1,.1,y,y+.1,-27,-7),u)
    for i in range(80):
        z = -27+i*.25
        m = block(-1,1,-.16,0,z,z+.25)
        m.vertices[:,0] *= 5.4-(m.vertices[:,2]+7)*.35
        yield 'plank',m
    for i,x in enumerate(np.linspace(-12,12,49)):
        yield 'rail',block(x-.07,x+.07,0,1.12,-26.87,-26.73)
        if i%4==0:
            yield 'finial',block(x-.12,x+.12,1.22,1.47,-26.92,-26.68)
    for y in (.22,.86,1.12):
        yield 'rail',block(-12.1,12.1,y,y+.1,-26.9,-26.7)


def hall(great):
    yield from fan()
    h = 8 if great else 5
    for i in range(56):
        z = -7+.25*i
        yield 'board',block(-9,9,-.16,0,z,z+.25)
    for x in range(-8,9,4):
        yield 'joist',block(x-.38,x+.38,-.84,-.16,-7,7)
        for z in (-6,0,6):
            yield 'pile',block(x-.36,x+.36,-6,-.84,z-.36,z+.36)
            if z or x:
                yield 'post',block(x-.3,x+.3,0,h,z-.3,z+.3)
        for s in (-1,1):
            yield from mitesaki(x,h,6*s,s)
    for s in (-1,1):
        yield 'lintel',block(-8,8,h-.45,h,s*6-.22,s*6+.22)
        yield 'plate',block(-10,10,h+1.8,h+2.14,s*7.8-.25,s*7.8+.25)
        for i in range(80):
            if s<0 and 19<i<60:
                continue
            x = -8+i*.2
            yield 'paper',block(x,x+.2,0,h-.45,s*6-.05,s*6+.05)
            yield 'renji',block(x,x+.035,0,h-.45,s*6-.09,s*6+.09)
        for x in range(-7,8,2):
            yield from light(x,h-.45,6*s,True)
        for j in range(1,h):
            yield 'renji',block(-8 if s>0 else 4,8,j,j+.05,s*6-.1,s*6+.1)
            if s<0:
                yield 'renji',block(-8,-4,j,j+.05,-6.1,-5.9)
    for x in range(-8,9,2):
        yield 'tie',block(x-.16,x+.16,h,h+.46,-6,6)
        for z in range(-4,5,2):
            yield from light(x,h,z,False)
    for i in range(4):
        yield 'dais',block(-4+i*.28,4-i*.28,.17*i,.17*(i+1),1+i*.25,5)
    yield from sori(12,10,5 if great else 9.8,2.6 if great else 5,h+2,rows=22)
    if great:
        for s in (-1,1):
            yield 'beam',block(-8,8,h+.46,h+.95,4*s-.32,4*s+.32)
            for x in range(-6,7,2):
                yield 'post',block(x-.21,x+.21,h+.95,15,4*s-.21,4*s+.21)
                yield from mitesaki(x,15,4*s,s)
            yield 'plate',block(-8,8,16.8,17.14,5.8*s-.25,5.8*s+.25)
            yield 'paper',block(-6,6,12,15,4*s-.07,4*s+.07)
        yield from sori(10,8,7.8,5,17,rows=22)
    y = 22 if great else 12
    yield 'ridge',block(-2.6,2.6,y,y+.48,-.31,.31)


def members():
    yield 'bay',block(-43,43,-6,-3.9,-31,14)
    for center in (-26,0,26):
        for role,m in hall(center==0):
            yield role,m.apply_translation([center,0,0])
    for center in (-13,13):
        for i in range(32):
            x = center-4+i*.25
            yield 'walk',block(x,x+.25,-.16,0,-5,-1)
        for z in (-4.75,-1.25):
            yield 'joist',block(center-4,center+4,-.74,-.16,z-.22,z+.22)
            for x in (center-3.5,center,center+3.5):
                yield 'pile',block(x-.22,x+.22,-6,-.74,z-.22,z+.22)
                yield 'rail',block(x-.1,x+.1,0,1,z-.1,z+.1)
            yield 'rail',block(center-4,center+4,1,1.15,z-.1,z+.1)
