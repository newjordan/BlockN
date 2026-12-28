"""Geunjeongjeon study: five by three bays, open double-height throne chamber."""
from math import pi
from core.architectural_geometry import extrude_profile
from .kigumi import block, _U, _W
from .huanghe import turn


def dapo():
    """Three advancing salmi, each top-notched to receive a widening transverse arm."""
    for j in range(3):
        a = .65+.27*j
        y,z = j*.6,-.6*(j+1)
        yield 'shoe',block(-.21,.21,y,y+.2,z+.39,z+.81)
        arm = extrude_profile([(-a,.2),(-.15,.2),(-.15,.4),(.15,.4),(.15,.2),
                               (a,.2),(a+.12,.6),(-a-.12,.6)],.3)
        yield 'arm',arm.apply_translation((0,y,z))
        nose = extrude_profile([(-.86,.2),(.2,.2),(.51,.69),(.15,.6),
                                (.15,.4),(-.15,.4),(-.15,.6),(-.86,.6)],.3)
        yield 'salmi',nose.apply_transform(
            [[0,0,1,0],[0,1,0,y],[ -1,0,0,z],[0,0,0,1]])
        for s in (-a,a):
            yield 'ear',block(s-.12,s+.12,y+.6,y+.8,z-.15,z+.15)


def face(r,front):
    upper = r==4
    w = r+8 if front else r
    seat = 17 if upper else 10
    yield 'beam',block(-w,w,seat-.6,seat,-r-.3,-r+.3)
    bearing = .21+(6 if upper else 2)*(2.2/(7.6 if upper else 12))**2
    yield 'purlin',block(-w-1.8,w+1.8,seat+2,seat+2+bearing,-r-2,-r-1.6)
    for x in range(-w,w,8):
        yield 'column',block(x-.39,x+.39,3,seat-.6,-r-.39,-r+.39)
        for k in range(3):
            for role,m in dapo():
                yield role,m.apply_translation((x+8*k/3,seat,-r))
        if not (front and x==-4 and not upper):
            base = 14.4 if upper else 3
            yield 'paper',block(x+.39,x+7.61,base,seat-.6,-r-.04,-r+.04)
            for i in range(25):
                u = x+.4+i*.3
                yield 'lattice',block(u-.04,u+.04,base,seat-.6,-r-.12,-r-.04)
            for i in range(10):
                h = base+i*(seat-.6-base)/10
                yield 'lattice',block(x+.36,x+7.64,h,h+.07,-r-.17,-r-.12)
    # Matched trapezoids on both sides of each hip; corners flare above the field.
    start = .4 if upper else 4
    n = 16 if upper else 24
    for j in range(n):
        d = start+(j+1-_W)*(r+4-start)/n
        width = d+(8 if front else 0)
        count = (w+4)*4
        for i in range(count):
            for role,l,h,b,t in [('kawara',0,1,0,.18),('roll',.42,.58,.18,.27),
                                  ('rafter',.28,.72,-.24,0)]:
                u = 2*(i+l+(h-l)*_U)/count-1
                m = block(0,1,b,t,0,1)
                m.vertices[:,0] = width*u
                m.vertices[:,2] = -d
                rise = (r+4-d)/(r+4-start)
                m.vertices[:,1] += seat+2.45+(6 if upper else 2)*rise**2+2*u**8*(1-rise)**2
                yield role,m


def members():
    for k in range(2):
        w,d = 31-5*k,23-5*k
        for i in range(-w,w):
            yield 'ishi',block(i,i+1,1.5*k,1.5*k+1.5,-d,d)
        for side in (-1,1):
            for i in range(10):
                z = side*(d+3.8-i*.4)
                yield 'approach',block(-5,5,1.5*k,1.5*k+.15*(i+1),z-.2,z+.2)
            for x in range(6,w):
                for s in (-1,1):
                    y = 1.5*(k+1)
                    yield 'approach',block(s*x-.1,s*x+.1,y,y+1.2,side*(d-1)-.1,side*(d-1)+.1)
                    yield 'approach',block(s*x-.5,s*x+.5,y+.95,y+1.1,side*(d-1)-.12,side*(d-1)+.12)
    for i in range(4):
        for r in (12,4):
            yield from turn(face(r,i%2==0),i*pi/2)
    yield 'ridge',block(-8.4,8.4,25.2,26,-.4,.4)
    for x in range(-12,13,4):
        yield 'tie',block(x-.26,x+.26,16,16.4,-4,4)
        yield 'king',block(x-.19,x+.19,16.4,25.2 if abs(x)<=8 else 19.4,-.19,.19)
    for i in range(5):
        yield 'dais',block(-5+i*.4,5-i*.4,3+i*.24,3.24+i*.24,-2+i*.5,3.4)
    yield 'throne',block(-1.6,1.6,4.2,4.9,.6,2.4)
    yield 'throne',block(-1.6,1.6,4.9,6.6,2.1,2.4)
    for x in (-2.8,2.8):
        for z in (.4,3):
            yield 'gold',block(x-.1,x+.1,4.2,8,z-.1,z+.1)
    for i in range(4):
        yield 'gold' if i%2 else 'arm',block(-3-i*.3,3+i*.3,8+i*.22,8.22+i*.22,-.2-i*.3,3.5+i*.3)
