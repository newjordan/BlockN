"""Podhale-inspired fiddle courts. Hewn spruce, Y up, metres; contemporary design."""
import numpy as np
from .kigumi import block, solid, _U, _V, _W
from .akita import rod


def hanger(x):
    """Drop through two mortises, then drive both fore-and-aft oak cotters."""
    for a,b in [(3.8,4),(4.2,10.8),(11,11.2)]:
        yield 'drop',block(x-.2,x+.2,a,b,-.2,.2)
    for y in (4,10.8):
        for a,b in [(-.2,-.09),(.09,.2)]:
            yield 'ear',block(x+a,x+b,y,y+.2,-.2,.2)
        yield 'cotter',block(x-.09,x+.09,y,y+.2,-.7,.7)


def crown():
    """One four-metre bay; continuous lower wall plate, relieved upper tie."""
    for x in (-11,11):
        yield 'plate',block(x-.4,x+.4,10,10.4,-2,2)
        for a,b in [(-2,-.4),(.4,2)]:
            yield 'horn',block(x-.4,x+.4,10.4,10.8,a,b)
        yield 'lap',block(x-.4,x+.4,10.4,10.8,-.4,.4)
    for a,b in [(-12,-11.4),(-10.6,-9.2),(-8.8,-5.2),(-4.8,4.8),
                (5.2,8.8),(9.2,10.6),(11.4,12)]:
        yield 'tie',block(a,b,10,10.8,-.4,.4)
    for x in (-9,-5,5,9):
        for a,b in [(-.4,-.2),(.2,.4)]:
            yield 'tie',block(x-.2,x+.2,10,10.8,a,b)
            yield 'bearer',block(x-.2,x+.2,4.2,4.7,a,b)
        yield from hanger(x)
    for x in (-7,7):
        for a,b in [(-2.5,-2.2),(-1.8,1.8),(2.2,2.5)]:
            yield 'bearer',block(x+a,x+b,4.2,4.7,-.4,.4)


def hall(peak):
    def height(r):
        return 11.4+(11-r)*.55 if r>=8 else 13.05+(peak-13.05)*(1-r/8)

    for i in range(96):
        yield 'board',block(-13,13,.6,.9,i*.5-24,i*.5-23.5)
    for z in range(-22,23,4):
        for role,m in crown():
            yield role,m.apply_translation((0,0,z))
        for s in (-1,1):
            x = s*11
            yield 'ishi',block(x-.8,x+.8,0,.6,z-.8,z+.8)
            yield 'post',block(x-.4,x+.4,.9,10,z-.4,z+.4)
            for t in (-1,1):
                yield 'brace',rod((x,7,z),(x,10,z+1.85*t),.16)
            yield 'strut',rod((s*3,10.8,z),(s*8,13.05,z),.21)
            yield 'queen',rod((s*8,10.8,z),(s*8,13.05,z),.21)
            yield 'scissor',rod((s*7,10.8,z+s*.2),(-s*4,height(4),z+s*.2),.17)
            for r in (4.65,9.35):
                x = s*r
                yield 'rail',block(x-.08,x+.08,6,6.14,z-2,z+2)
                for j in range(12):
                    t = z-2+(j+.5)/3
                    yield 'spindle',rod((x,4.86,t),(x,6,t),.055)
            for j in range(12):
                x = s*7-1.8+j*.3
                yield 'deck',block(x,x+.3,4.7,4.86,z-2,z+2)
            for a,b in [(4.5,5.2),(8.8,9.5)]:
                lo,hi = sorted((s*a,s*b))
                for t in (-2,.2):
                    yield 'deck',block(lo,hi,4.7,4.86,z+t,z+t+1.8)
    for s in (-1,1):
        for r in (8,11):
            x = s*r
            yield 'purlin',block(x-.24,x+.24,10.8 if r==11 else height(r)-.24,height(r),-26,26)
        for j in range(28):
            r = j*.5 + (_U if s>0 else 1-_U)*.5
            h = np.array([height(v) for v in r])
            for k in range(104):
                z = -26+.5*(k+_W)
                role = 'copper' if j in (15,27) else 'kawara' if (k+j//4)%5 else 'larch'
                yield role,solid(np.column_stack((s*r,h+.36+.12*_V,z)))
                if k%4==0:
                    yield 'rafter',solid(np.column_stack((s*r,h+.36*_V,z+.425-.35*_W)))
        z = s*22.5
        yield "lintel",block(-10,10,10.8,11.45,z-.5,z+.5)
        for i in range(-39,40):
            x = i*.2
            yield 'gable',block(x-.1,x+.1,11.45,height(abs(x)+.1),z-.1,z+.1)
            if i%2==0:
                yield 'ray',rod((0,11.7,z+s*.18),(x,height(abs(x))-.35,z+s*.18),.08)
        yield 'sun',rod((0,11.7,z),(0,11.7,z+s*.5),1.15)
        yield 'finial',rod((0,peak,z+s*3),(0,peak+3,z+s*3),.17)
    yield 'ridge',block(-.24,.24,peak-.25,peak+.65,-26,26)


def members():
    yield 'meadow',block(-81,81,-.4,0,-61,29)
    for i in range(-2,3):
        for role,m in hall(34-5*abs(i)):
            yield role,m.apply_translation((32*i,0,-8*i*i))
        if i<2:
            z = -4*(i*i+(i+1)**2)
            for j in range(24):
                x = 32*i+13+j*.25
                yield 'bridge',block(x,x+.25,.6,.9,z-4,z+4)
