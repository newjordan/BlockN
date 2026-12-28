"""Kartli-inspired council palace. Five open gvirgvini, metres, Y up.
An imagined monumental enlargement, not a reconstruction.
"""
from math import cos, sin, pi
from core.architectural_geometry import extrude_profile
from .kigumi import block, solid, _U, _V, _W
from .garan import place

TURN = pi/12
RATIO = 1/(cos(TURN)+sin(TURN))


def rotate(m, a):
    x,y,z = m.vertices.copy().T
    m.vertices[:,0] = x*cos(a)-z*sin(a)
    m.vertices[:,2] = x*sin(a)+z*cos(a)
    return m


def crib(r):
    """Lower pair cut down from above; inverted pair drops vertically over it."""
    end = r+.67
    edge = [(-end,1)]
    for x in (-r,r):
        edge.extend([(x-.3,1),(x-.3,.5),(x+.3,.5),(x+.3,1)])
    beam = extrude_profile(edge+[(end,1),(end,0),(-end,0)],.6)
    for side in (-1,1):
        yield 'bed',beam.copy().apply_translation([0,0,side*r])
    for side in (-1,1):
        m = beam.copy()
        m.vertices[:] = m.vertices[:,[2,1,0]]*[1,-1,1]+[side*r,1,0]
        yield 'lock',m


def skirt(r, n):
    # Mitred trapezoids; stop at the projecting log tails.
    for j in range(14):
        d = (j+_W)/14
        z = r+.3+1.35*d
        width = z-.375*(j<4)
        for i in range(n):
            x = width*(2*(i+.98*_U)/n-1)
            yield 'kawara',solid(list(zip(x,.82-.63*d+.07*_V,z)))
    for i in range(-8,9):
        m = block(i*r/9-.07,i*r/9+.07,.68,.82,r+.3,r+1.65)
        m.vertices[:,1] -= (m.vertices[:,2]-r-.3)*.63/1.35
        yield 'rib',m


def crown():
    # Each new corner centre lies on a beam centreline of the preceding square.
    for k in range(10):
        r = 9*RATIO**k
        for role,m in crib(r):
            yield role,rotate(m,k*TURN).apply_translation([0,k,0])
        for side in range(4):
            for role,m in skirt(r,round(6*r)):
                yield role,rotate(m,k*TURN+side*pi/2).apply_translation([0,k,0])


def elevation():
    for i in range(-3,3):
        x = i*3
        yield 'post',block(x-.32,x+.32,0,13,8.68,9.32)
        for h in (1,6,11.8):
            yield 'band',block(x-.4,x+.4,h,h+.22,8.6,9.4)
        for y in (0,7):
            if y==0 and i in (-1,0):
                continue
            for j in range(12):
                h = y+j*.29
                yield 'plank',block(x+.32,x+2.68,h,h+.28,8.8,9.15)
            for j in range(1,9):
                a = x+.32+2.36*j/9
                yield 'screen',block(a-.045,a+.045,y+3.47,y+5.35,8.91,9.06)
        for y in (5.35,12.35):
            yield 'lintel',block(x+.32,x+2.68,y,y+.65,8.7,9.3)
            for s in (-1,1):
                for t in (-1,1):
                    m = block(x+1.5,x+2.27,y+.29,y+.36,9.3,9.39)
                    m.vertices[:,1] += t*(2.27+x-m.vertices[:,0])*.37
                    m.vertices[:,0] = x+1.5+s*(m.vertices[:,0]-x-1.5)
                    if s<0:
                        m.invert()
                    yield 'carving',m
        yield 'console',block(x+1.33,x+1.67,6.05,6.7,7.15,10.94)
        yield 'rail',block(x,x+3,8.1,8.26,10.65,10.85)
        for j in range(12):
            a = x+.25*j
            yield 'baluster',block(a,a+.09,7,8.1,10.68,10.81)
    for j in range(8):
        z = 9.4+.2*(j+_W)
        yield 'board',solid(list(zip((2*_U-1)*z,6.7+.3*_V,z)))
    for x in (-7.5,-4.5,-1.5,1.5,4.5,7.5):
        yield 'mast',block(x-.28,x+.28,0,6.05,10.37,10.93)
        yield 'inner',block(x-.28,x+.28,0,6.05,7.25,7.81)
    for j in range(7):
        z = 7.2+.2*(j+_W)
        yield 'board',solid(list(zip((2*_U-1)*z,6.7+.3*_V,z)))


def hall():
    yield 'ishi',block(-11.3,11.3,-.8,-.2,-11.3,11.3)
    for j in range(90):
        yield 'board',block(-11.25,11.25,-.2,0,j*.25-11.25,j*.25-11.001)
    yield 'hearth',block(-2,2,0,.35,-2,2)
    for side in range(4):
        yield from place(elevation(),0,0,side)
    for role,m in crown():
        yield role,m.apply_translation([0,13,0])


def members():
    yield from hall()
    for x in (-20,20):
        for z in (-12,12):
            yield "ishi",block(x-7.345,x+7.345,-.8,-.52,z-7.345,z+7.345)
            yield from place(hall(),x,z,scale=.65)
    yield 'court',block(-29,29,-1,-.8,-21,21)
