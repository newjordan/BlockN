"""Hakone Kago: conjectural reciprocal shrine sleds. Metres, Y up."""
from math import atan, cos, sin, pi
from trimesh.transformations import rotation_matrix
from .chichibu import roundwood, SIGNS, roof, place
from .echigo_toro import seats
from .woolhall import block, cut_stock

PITCH = -atan(5/12)
RAMP = rotation_matrix(PITCH,[1,0,0])
START = (12,110)


def scarf():
    """Complementary stepped lap with two oak keys through both lips."""
    z = [-6.5,-1,-.6,-.4,0,.4,.6,1,6.5]
    y = [-.6,-.38,-.32,-.28,-.22,0]
    # Split each keyway across its local bed.
    for side,role in enumerate(('toe','heel')):
        def keep(i,j,k):
            if k==2 and j in (1,2) or k==5 and j in (2,3):
                return False
            return (j >= (5 if k==0 else 2 if k<4 else 3 if k<7 else 0)) == bool(side)
        yield role,cut_stock([-.24,.24],y,z,keep)
    for s in SIGNS:
        yield 'key',block(-.36,.36,-.35+.03*s,-.25+.03*s,.5*s-.1,.5*s+.1)


def track():
    for i in range(130):
        for s in SIGNS:
            a,b = sorted((2.5*s,7.6*s))
            yield 'sleeper',block(a,b,-.94,-.6,i,i+.38)
            yield 'bed',block(a,b,-2,-.94,i,i+1)
    for s in SIGNS:
        for x in (4*s,6*s):
            for j in range(10):
                yield from place(scarf(),x,13*j+6.5)
    yield 'axle',roundwood(.36,2,0,-.6,124)
    yield 'sheave',roundwood(4.94,.32,0,.39,124,.37)
    for y in (.29,.71):
        yield 'rim',roundwood(5.14,.1,0,y,124,4.6)
    for i in range(24):
        m = block(4.94,5.06,.49,.61,0,1)
        for v in m.vertices:
            a = (i+v[2])*pi/24
            v[0],v[2] = v[0]*cos(a),124+v[0]*sin(a)
        yield 'return',m


def car():
    for s in SIGNS:
        x = s*1.
        yield 'skid',block(x-.2,x+.2,0,.3,-3,3).apply_transform(RAMP)
        for z in (-2,0,2):
            m = block(x-.17,x+.17,0,1.85,z-.18,z+.18)
            for v in m.vertices:
                if not v[1]:
                    v[1] = .325+5*v[2]/12
            yield 'strut',m
    yield 'hitch',block(-.8,.8,.3,.8,-.2,.2).apply_transform(RAMP)
    for i in range(16):
        yield 'deck',block(-1.8,1.8,1.85,2.1,.35*i-2.8,.35*i-2.45)
    for s in SIGNS:
        x = 1.42*s
        for z in (-2,0,2):
            yield 'red',block(x-.13,x+.13,2.1,5,z-.13,z+.13)
        yield 'plate',block(x-.15,x+.15,5,5.2,-3,3)
        for r,m in seats(x,x,2.25,5.3,1.4,9,5.2):
            m.vertices[:,2] *= .5
            yield r,m
        for j in range(16):
            z = .3*j-2.4
            yield 'lath',block(x-.05,x+.05,2.1,4.85,z,z+.04)
            yield 'amber',block(x-.03,x+.03,3,4.85,z+.04,z+.3)
    yield from roof(2.25,3,5.3,1.4,9,16)


def moving():
    for s,d in zip(SIGNS,START):
        for r,m in car():
            yield r,m.apply_translation([5*s,5*d/13,12*d/13])
        yield 'rope',block(5*s-.06,5*s+.06,.49,.61,d+.2,124).apply_transform(RAMP)


def terrace(i_level):
    yield 'ishi',block(-2.45,2.45, -3-5*i_level,-1,0,12)
    for i in range(30):
        yield 'tread',block(-2.45,2.45,-1,(i+1)/6,.4*i,.4*i+.4)
    for s in SIGNS:
        for i in range(30):
            yield 'rail',block(2.32*s-.06,2.32*s+.06,(i+1)/6,(i+1)/6+1,.4*i,.4*i+.14)
        a,b = sorted((2.48*s,8.7*s))
        yield 'ishi',block(a,b, -3-5*i_level,-2.3,0,12)
        for i in range(6):
            z = 2*i
            m = block(a,b,-2.3,0,z,z+2)
            for v in m.vertices:
                if not v[1]:
                    v[1] = 5*v[2]/12-13/6
            yield 'bank',m
        x = s*8.1
        yield 'red',roundwood(.49,13.15,x,-2.15,0)
        yield 'gold',roundwood(.58,.45,x,10.55,0)
        a,b = sorted((8.7*s,20.7*s))
        yield 'ishi',block(a,b, -3-5*i_level,-.24,0,12)
        for j in range(30):
            yield 'board',block(a,b,-.24,0,.4*j,.4*j+.4)
        for u in (10*s,19.4*s):
            for z in (1,3.5,6,8.5,11):
                yield 'red',block(u-.22,u+.22,0,6,z-.22,z+.22)
            yield 'plate',block(u-.23,u+.23,6,6.3,0,12)
            yield from place(seats(u,u-14.7*s,6,6.4,3.6,15,6.3),0,6)
        for j in range(60):
            z = j*.2
            yield 'renji',block(20*s-.04,20*s+.04,0,5.8,z,z+.04)
            yield 'paper',block(20*s-.02,20*s+.02,0,5.8,z+.04,z+.2)
        for j in range(4):
            for k in range(5):
                u,v = 14.7*s+2*j-3,2+2*k
                yield 'mat',block(u-.96,u+.96,0,.06,v-.96,v+.96)
                yield 'seat',block(u-.45,u+.45,.06,.18,v-.45,v+.45)
        yield from place(roof(6,6,6.4,3.6,15,24),14.7*s,6)
    yield 'red',block(-9,9,9.2,9.8,-.18,.18)
    yield 'red',block(-10,10,11,11.54,-.44,.44)
    yield 'cap',block(-10.4,10.4,11.54,11.94,-.55,.55)
    yield 'gold',block(-.68,.68,9.8,11,-.24,.24)


def members():
    for r,m in track():
        yield r,m.apply_transform(RAMP)
    for i in range(10):
        for r,m in terrace(i):
            yield r,m.apply_translation([0,5*i,12*i])
    yield from moving()
