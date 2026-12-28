"""Svaneti-inspired ridge village. Imagined all-timber towers, metres Y up."""
import numpy as np
from core.architectural_geometry import extrude_profile
from .garan import place
from .kigumi import block, solid, _U, _V, _W


def socket():
    """Drop the flared arm into a blind plan socket before laying the deck."""
    seam = [(-.13,4),(-.28,3.4),(.28,3.4),(.13,4)]
    for role,path in [('sleeper',[(-.8,3.2),(-.8,4),*seam,(.8,4),(.8,3.2)]),
                      ('arm',[(-.23,4),*seam,(.23,4),(.23,5.3),(-.23,5.3)])]:
        m = extrude_profile(path,.5)
        m.vertices[:] = m.vertices[:,[0,2,1]]*[1,1,-1]+[0,.25,0]
        yield role,m
    yield 'corbel',block(-.18,.18,-.4,0,-4.85,-4)
    yield 'heel',block(-.18,.18,-.8,-.4,-4.5,-4)


def parapet():
    for x in (-2.4,-.8,.8,2.4):
        yield from place(socket(),x,0)
    yield 'corner',block(-4,-3.2,0,.5,-4,-3.2)
    for i in range(34):
        x = -5.25+i*.25
        yield 'board',block(x,x+.25,.5,.72,-5.25,-3.25)
    for i in range(7):
        x = -5.25+i*1.5
        yield 'post',block(x,x+.3,.72,3.32,-5.25,-4.95)
        for k in range(6):
            y = .72+.21*k
            yield 'shield',block(x+.3,x+1.5,y,y+.21,-5.23,-5.04)
        for s in (-1,1):
            for k in range(4):
                u = x+.9+s*(.55-.06*k)
                yield 'carving',block(u-.05,u+.05,1.98+.21*k,3.32,-5.24,-5.03)
    yield 'plate',block(-5.25,4.95,3.32,3.68,-5.25,-4.95)


def roof():
    for s in (-1,1):
        for i in range(42):
            z = (i-21)*.29
            for j in range(18):
                d = (j+(_U if s==1 else 1-_U))/3
                y = 5.73-d/3
                yield 'slate',solid(np.column_stack((s*d,y+.11*_V,z+.29*_W)))
            if i%2==0:
                d = 6*(_U if s==1 else 1-_U)
                yield 'rafter',solid(np.column_stack((s*d,5.43-d/3+.3*_V,z+.16*_W)))


def storey(base,top):
    # Offset ladder well common to every floor; log walls laid pinwheel fashion.
    for i in range(32):
        x = -3.2+.2*i
        yield 'floor',block(x,x+.2,0,.2,-3.2,1.6 if 11<=i<16 else 3.2)
    if top:
        for i in range(26):
            x = -3.25+i*.25
            yield "board",block(x,x+.25,4.5,4.72,-3.25,1.6 if 9<=i<13 else 3.25)
        for x in (-2,1):
            yield "binder",block(x,x+.3,4,4.5,-3.2,3.2)
    for x in (-.95,-.05):
        yield 'stile',block(x-.05,x+.05,.2 if base else 0,4.72 if top else 4,2.3,2.42)
    for i in range(12):
        yield 'tread',block(-.9,-.1,.44+i*.32,.52+i*.32,2.31,2.41)
    for i in range(9):
        z = -3.2+.75*i
        if z>=1.6:
            yield 'joist',block(-3.2,-1,3.68,4,z,z+.22)
            yield 'joist',block(0,3.2,3.68,4,z,z+.22)
        else:
            yield 'joist',block(-3.2,3.2,3.68,4,z,z+.22)
    for side in range(4):
        def wall():
            for i in range(16):
                door = base and not side and i<11
                gap = 1 if door else .24 if 6<=i<11 else 0
                for a,b in [(-4,-gap),(gap,3.2)] if gap else [(-4,3.2)]:
                    yield ('log' if i%3 else 'larch'),block(a,b,i/4,(i+1)/4,-4,-3.2)
            yield 'pillar',block(-3.2,-2.8,.2,3.68,-3.2,-2.8)
        yield from place(wall(),0,0,side)


def tower(n):
    for j in range(n):
        for role,m in storey(j==0,j==n-1):
            yield role,m.apply_translation([0,4*j,0])
    for side in range(4):
        for role,m in place(parapet(),0,0,side):
            yield role,m.apply_translation([0,4*n,0])
    for role,m in roof():
        yield role,m.apply_translation([0,4*n,0])


def members():
    for row,heights in enumerate([(4,6,4),(6,7),(5,6)]):
        z = 16*row
        yield 'ridgebank',block(-24,24,-2,row*4,z-8,z+8)
        for i,n in enumerate(heights):
            x = (i-(len(heights)-1)/2)*16+(0 if not row else 5 if row==1 else -5)
            for role,m in place(tower(n),x,z):
                yield role,m.apply_translation([0,row*4,0])
