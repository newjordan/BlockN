"""Quilla: imagined Chiloé piling church. Parabolic alerce frames, Y up, metres."""
from math import pi, sin, cos
import numpy as np
from .garan import place, slope
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


FRAMES = range(-30,31,3)


def crown():
    """Engage re-entrant hooks across the width; drive two opposed keys last."""
    x = [-2,-.9,-.46,-.2,.2,.46,.9,2]
    y = [18,18.17,18.28,18.52,18.63,18.8]
    for side,name in enumerate(('port','starboard')):
        def keep(i,j,k):
            return not (i==3 and j==2) and (i >= (1,5,3,2,6)[j]) == side
        yield name,cut_stock(x,y,[-.36,.36],keep)
    seam = 18.4+.12*(_W-.5)
    for name,a,b in [('drift',18.28,seam),('lock',seam,18.52)]:
        yield name,solid(np.column_stack((-.2+.4*_U,a+(b-a)*_V,_W-.5)))


def arch(x):
    return 18-np.maximum(0,x-2)**2/8


def aisle():
    for z in FRAMES:
        for x,h in [(10,10),(15,6)]:
            yield 'pile',block(x-.44,x+.44,-4,0,z-.44,z+.44)
            yield 'column',block(x-.34,x+.34,1,h,z-.34,z+.34)
            for j in range(4):
                d = .4+j*.09
                yield 'capital',block(x-d,x+d,h-.8+j*.2,h-.6+j*.2,z-d,z+d)
        for i in range(16):
            a = 2+i*.5
            yield slope('rib',a,a+.5,z-.36,z+.36,lambda x,z: arch(x),.8)
        yield slope('outrigger',10,16,z-.25,z+.25,lambda x,z: 10-.8*(x-10),.48)
    for i in range(40):
        a = i*.25
        yield slope('lining',a,a+.25,-30.5,30.5,lambda x,z: arch(x)+.8,.16)
    for i in range(126):
        z = -31.5+i*.5
        for j in range(64):
            a = j*.25
            def height(x,z):
                return (arch(x)+.96 if j<40 else 10.48-.8*(x-10))
            yield slope(('rust','umber','cedar')[(i*i+j+2*(i//3))%3],a,a+.25,z,z+.5,height,.13)
    yield 'flashing',block(10,10.16,10.48,11.09,-31.5,31.5)
    for z in list(FRAMES)[:-1]:
        for i in range(12):
            t = z+.34+.193*i
            low = 2<i<9
            yield 'wall',block(14.9,15.1,1,2 if low else 6,t,t+.19)
            if low:
                h = 5.2-.12*abs(i-5.5)
                yield 'wall',block(14.9,15.1,h,6,t,t+.19)
                for j in range(8):
                    y = 2+j*(h-2)/8
                    yield ('sea','sun')[(i+j)%5==0],block(14.96,15.04,y,y+(h-2)/8-.02,t,t+.17)
    for z in range(-26,24):
        yield 'seat',block(2,8,1.46,1.6,z,z+.48)
        yield 'seat',block(2,8,1.6,2,z,z+.1)
        for x in (2,5,7.8):
            yield 'leg',block(x,x+.2,1,1.46,z,z+.48)


def beacon():
    for x in range(-6,7,3):
        for z in (-42,-36,-31):
            if x and (abs(x)==6 or z==-42):
                yield 'column',block(x-.38,x+.38,1,9,z-.38,z+.38)
                yield 'pile',block(x-.45,x+.45,-4,0,z-.45,z+.45)
    yield 'choir',block(-7,7,9,9.6,-43,-30.5)
    for i in range(8):
        theta = i*pi/4
        def ring(a,b,y,h,r,s):
            t = r+(s-r)*_V-.24*_W
            u = (a+(b-a)*_U)*t*np.tan(pi/8)
            return solid(np.column_stack((u*cos(theta)+t*sin(theta),y+h*_V,
                                          u*sin(theta)-t*cos(theta)-36.8)))
        for y,h,r,s in [(9.6,11,5,5),(20.6,4,5.8,3.6),(24.6,6,3.6,3.6),
                        (30.6,3,4.3,2.2),(33.6,5,2.2,2.2),(38.6,12,3,.32)]:
            for j in range(16):
                a = j/8-1
                if r==s:
                    if y<24 or j<3 or j>=13:
                        yield 'tower',ring(a,a+.125,y,h,r,s)
                else:
                    for k in range(12):
                        d = (s-r)/12
                        yield ('sea','patina')[j%2],ring(a,a+.125,y+h*k/12,h/12,r+k*d,r+(k+1)*d)
            yield 'trim',ring(-1,1,y,.26,r+.16,r+.16)
    yield 'sun',block(-.16,.16,50,54,-37,-36.6)
    yield 'sun',block(-1.3,1.3,52.6,53,-37,-36.6)


def members():
    yield 'tide',block(-25,25,-4.3,-4,-52,38)
    for z in FRAMES:
        yield from place(crown(),0,z)
        for x in (-5,0,5):
            yield 'pile',block(x-.44,x+.44,-4,0,z-.44,z+.44)
        yield 'joist',block(-16,16,0,.7,z-.36,z+.36)
    for i in range(160):
        a = -16+i*.2
        yield 'deck',block(a,a+.197,.7,1,-30.5,30.5)
    yield 'deck',block(-7,7,0,1,-46,-30.5)
    for side in (0,2):
        yield from place(aisle(),0,0,side)
        for i in range(150):
            x = -15+i*.2
            u = abs(x+.1)
            h = arch(u)+.8 if u<10 else 10.48-.8*(u-10)
            yield 'wall',block(x,x+.197,7 if side==0 and u<2 else 1,h,-30.7,-30.5)
    yield from beacon()
    yield 'altar',block(-4,4,1,2.3,26,28)
    yield 'sun',block(-.25,.25,2.3,13,27,27.5)
    yield 'sun',block(-3,3,10,10.5,27,27.5)
