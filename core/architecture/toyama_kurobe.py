"""Kurobe snow railway — imagined hinoki avalanche galleries, metres Y up."""
import numpy as np
from .hakone_kago import RAMP, PITCH, car, SIGNS, roundwood
from .garan import slope
from .hida import timber
from .woolhall import block, cut_stock

START = (12,240)
TURN = 254


def frame(taper=.18):
    """Stackable 5 m bent. Opposed folding keys meet on an inclined bed."""
    yield 'nuki',cut_stock(
        [-9.4,-8.84,-8.44,8.44,8.84,9.4],[-.38,-.21,.21,.38],[-.28,.28],
        lambda i,j,k: j!=1 or i not in (1,3))
    for s in SIGNS:
        yield 'pier',cut_stock([8*s-.44,8*s+.44],[-2.5,-.38,.38,2.5],[-.44,-.28,.28,.44],
                               lambda i,j,k: j!=1 or k!=1)
        for t in SIGNS:
            m = block(*sorted([8.64*s,8.64*s+t*.2]),-.21,.21,-.65,.65)
            x,y,z = m.vertices.T
            mid = x==8.64*s
            x[mid] += taper*z[mid]
            yield 'inlay' if t==s else 'wedge',m


def bent(i):
    h,z = 2.5*i,6*i
    levels = 2+min(i,40-i)
    for j in range(levels):
        y = h-5*(j+1)
        for r,m in frame():
            yield r,m.apply_translation([0,y,z])
        for s in SIGNS:
            yield 'brace',timber((7.56*s,y+2,z),(2*s,y-2.5,z),.16)
            yield 'mast',block(2*s-.3,2*s+.3,y-2.5,y+2.5,z+.28,z+.88)
            if i<40 and j<2+min(i+1,39-i):
                x = 7.46*s
                yield 'red',timber((x,y-2*s,z),(x,y+2.5+2*s,z+6),.15)
                yield 'sill',timber((8*s,y+1,z),(8*s,y+3.5,z+6),.16)
    for x in (-8,-2,2,8):
        y = h-5*levels-2.5
        yield 'ishi',block(x-.96,x+.96,y-1,y,z-.96,z+1.1)
    yield 'cap',block(-9,9,h-2.5,h-1.9,z-.48,z+.88)
    if i==40:
        return
    def grade(x,d):
        return 5*d/12
    for x in (-8,-6,-4,4,6,8):
        yield slope('girder',x-.31,x+.31,z,z+6,lambda x,d: grade(x,d)-1.9,1.9-.94*13/12)
    if 13<=i<22:
        return
    for s in SIGNS:
        x = 8*s
        yield 'red',block(x-.29,x+.29,h-1, h+10,z-.29,z+.29)
        yield 'knee',timber((x,h+6,z),(4*s,h+10,z),.2)
        for j in range(3):
            w = .48+.4*j
            yield 'gold',block(x-w,x+w,h+9.4+j*.2,h+9.6+j*.2,z-.33,z+.33)
        for j in range(24):
            d = z+.25*j
            yield slope('renji',x-.08,x+.08,d,d+.07,grade,3.8)
            yield slope('amber',x-.035,x+.035,d+.07,d+.25,grade,3.6)
        yield slope('red',x-.16,x+.16,z,z+6,lambda x,d: grade(x,d)+3.8,.21)
        for j in range(16):
            a,b = sorted([s*j*.75,s*(j+1)*.75])
            def surface(x,d):
                return grade(x,d)+10+6*(1-abs(x)/12)**1.6
            for k in range(12):
                d = z+.5*k
                yield slope('snow' if k not in (0,11) else 'kawara',a,b,d,d+.5,surface,.32)
            for k in range(4):
                d = z+1.5*k
                yield slope('taruki',a,b,d,d+.16,lambda x,d: surface(x,d)-.33,.33)
    yield 'red',block(-11,11,h+10,h+10.5,z-.27,z+.27)
    yield 'king',block(-.28,.28,h+10.5,h+15.7,z-.22,z+.22)
    yield slope('ridge',-.25,.25,z,z+6,lambda x,d: grade(x,d)+16,.8)


def railway():
    for i in range(260):
        if i==TURN:
            continue
        for s in SIGNS:
            yield 'sleeper',block(*sorted((2.5*s,8.5*s)),-.94,-.6,i,i+.42)
    for s in SIGNS:
        for x in (4*s,6*s):
            for i in range(20):
                yield 'rail',block(x-.25,x+.25,-.6,0,13*i,13*i+13)
    yield 'axle',roundwood(.36,2,0,-.6,TURN)
    yield 'bearing',block(-7,7,-.94,-.6,TURN-.5,TURN+.5)
    for j in range(48):
        m = block(4.94,5.06,.49,.61,0,1)
        for v in m.vertices:
            a = (j+v[2])*np.pi/48
            v[0],v[2] = v[0]*np.cos(a),TURN+v[0]*np.sin(a)
        yield 'return',m


def moving():
    for s,d in zip(SIGNS,START):
        for r,m in car():
            yield r,m.apply_translation([5*s,5*d/13,12*d/13])
        for t in SIGNS:
            for j in range(6):
                x,z = 5*s+t*.94,12*d/13+.72*j-1.8
                yield 'seat',block(x-.32,x+.32,5*d/13+2.1,5*d/13+2.54,z-.34,z+.34)
        yield 'rope',block(5*s-.06,5*s+.06,.49,.61,d+.2,TURN).apply_transform(RAMP)
    for r,m in wheel():
        yield r,m.apply_translation([0,0,TURN]).apply_transform(RAMP)


def wheel():
    yield 'hub',roundwood(.84,.7,0,.2,0,.37)
    yield 'ring',roundwood(4.94,.32,0,.39,0,4.55)
    for y in (.29,.71):
        yield 'rim',roundwood(5.14,.1,0,y,0,4.55)
    for i in range(16):
        a = np.pi*i/8
        yield 'spoke',timber((.8*np.cos(a),.55,.8*np.sin(a)),(4.6*np.cos(a),.55,4.6*np.sin(a)),.13)


def members():
    for i in range(41):
        yield from bent(i)
    for r,m in railway():
        yield r,m.apply_transform(RAMP)
    yield from moving()
