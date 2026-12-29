"""Imagined Maramureș ridge pilgrimage. Oak cage and five-spired crowns; metres Y up."""
from itertools import product
from .garan import place, slope
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock
from .mara_choir import bell


SIGNS = (-1,1)


def cage(span=4):
    """Drop two pairs of complementary laps over four shoulders, then drive tusks."""
    for x,z in product((-span,span),repeat=2):
        m = cut_stock([-.6,-.16,-.08,.08,.16,.6],[0,30,31.2,31.44,31.7],
                      [-.6,-.16,.16,.6],lambda i,j,k: not j or
                      (k==1 and 1<=i<=3 and (i,j)!=(2,2)))
        yield 'oak',m.apply_translation([x,0,z])
        yield 'tusk',block(x-.08,x+.08,31.2,31.44,z-.73,z+.73)
    axis = [-span-1,*[s*span+d for s in SIGNS for d in (-.42,-.16,.16,.42)],span+1]
    for turn in (0,1):
        for s in SIGNS:
            m = cut_stock(axis,[30,30.6,31.2],[-.42,-.16,.16,.42],
                lambda i,j,k: i in (0,4,8) or (j==turn and not (i in (2,6) and k==1)))
            m.apply_translation([0,0,s*span])
            yield from place([('return' if turn else 'bearer',m)],0,0,turn)


def skin(n,h,r,t):
    for j in range(n):
        for i in range(10):
            m = block(-1+i/5,-1+(i+1)/5,j/n,(j+1)/n,0,.14)
            x,y,z = m.vertices.T
            z += r+(t-r)*y
            x *= z
            y *= h
            yield ('slate','ash','silver')[(i+j*j)%3],m


def spire(n,h,r):
    for q in range(4):
        yield from place(skin(n,h,r,.18),0,0,q)
        yield from place([('rib',timber((0,0,r),(0,h,.18),.16))],0,0,q)
    yield 'gilt',block(-.14,.14,0,h+3,-.14,.14)
    yield 'gilt',block(-1,1,h+1.7,h+2,-.14,.14)


def lift(stream,y):
    for role,m in stream:
        yield role,m.apply_translation([0,y,0])


def tower():
    yield from cage()
    yield from lift(bell(),31.7)
    for q in range(4):
        yield from place(lift(skin(6,4,6,3.6),31.7),0,0,q)
        yield from place([("curb",block(-4.4,4.4,31.2,31.7,3.2,3.56))],0,0,q)
        yield from place(wall(q in (0,2)),0,0,q)
    yield 'cap',block(-3.6,3.6,35.4,35.7,-3.6,3.6)
    yield from lift(spire(34,24,3.65),35.7)
    for x,z in product((-4.65,4.65),repeat=2):
        yield 'plinth',block(x-1.1,x+1.1,31.7,32.9,z-1.1,z+1.1)
        yield from place(lift(spire(10,10,1.55),47),x,z,scale=.7)
    for i in range(40):
        yield 'deck',block(-5,5,24.6,25,-5+i/4,-4.75+i/4)


def wall(door):
    for i in range(48):
        for a,b in ([(-3.4,-1.5),(1.5,3.4)] if door and i<9 else [(-3.4,3.4)]):
            yield 'log' if i%3 else 'cedar',block(a,b,i/2,(i+1)/2,3.8,4.2)
    for i in range(20):
        yield 'baluster',block(-5+i/2,-4.8+i/2,25,26.5,4.6,4.8)
    yield 'rail',block(-5,5,26.5,26.7,4.5,4.9)
    for s in SIGNS:
        yield 'brace',timber((3.4*s,27,4),(1.2*s,30,4),.32)
        yield 'brace',timber((4*s,22,4),(4*s,24.6,4.85),.34)
    yield 'plate',block(-4,4,24,24.6,3.7,4.3)


def nave():
    for s in SIGNS:
        for i in range(24):
            a,b = sorted([s*i/3,s*(i+1)/3])
            for j in range(52):
                yield slope(('ash','slate','silver')[(i*j+j)%3],a,b,-5+j/2,-4.5+j/2,
                            lambda x,z:21-1.8*s*x,.26)
        for z in range(-4,21,2):
            yield 'rafter',timber((0,20.6,z),(7.6*s,6.92,z),.22)
            yield 'post',block(6*s-.2,6*s+.2,0,9.4,z-.2,z+.2)
            yield 'brace',timber((6*s,6,z),(3.6*s,9.3,z),.16)
            if s==1:
                yield 'tie',block(-6.2,6.2,9.4,9.8,z-.18,z+.18)
            for i in range(19):
                if z==20 or 6<=i<=13 and z%4: continue
                yield 'cedar' if i%2 else 'log',block(6*s-.14,6*s+.14,i*.49,(i+1)*.49,z,z+2)
        for i in range(16):
            z = i-2
            yield 'seat',block(3*s-1.8,3*s+1.8,.45,.62,z,z+.54)
            for x in (1.6,4.4):
                yield 'leg',block(s*x-.1,s*x+.1,.1,.45,z,z+.54)
        for z in (-5,20):
            for i in range(15):
                a,b = sorted([s*i*.4,s*(i+1)*.4])
                yield 'gable',block(a,b,4.5 if z<0 and i<4 else 0,20.6-.72*(i+1),z,z+.25)
    for i in range(50):
        yield 'floor',block(-6,6,0,.1,-5+i/2,-4.5+i/2)
        yield 'wine' if i%4 else 'gilt',block(-1,1,.1,.15,-5+i/2,-4.5+i/2)
    yield 'altar',block(-2,2,.15,1.5,16,18)
    for i in range(-5,6):
        yield 'gilt',block(i-.48,i+.48,.1,8,19,19.25)
        for j in range(4):
            yield 'blue' if (i+j)%2 else 'wine',block(i-.4,i+.4,.3+2*j,1.9+2*j,18.9,19)


def church():
    yield from place(tower(),0,-10)
    for s in SIGNS:
        yield "portal",block(1.5*s-.14,1.5*s+.14,0,4.5,-5.8,-5)
    yield "lintel",block(-1.7,1.7,4.5,5,-5.8,-5)
    yield 'threshold',block(-1.5,1.5,0,.1,-14,-5)
    yield from nave()


def members():
    yield 'hill',block(-48,48,-9,0,-50,45)
    for s in SIGNS:
        for z in (-27,15):
            yield from place(church(),31*s,z,scale=.92 if z>0 else .78)
    yield 'hill',block(-15,15,0,7,-22,34)
    yield from lift(place(church(),0,0,scale=1.4),7)
    for j in range(35):
        yield 'step',block(-4,4,0,(j+1)/5,-43+.6*j,-42.4+.6*j)
    for j in range(5):
        yield 'path',block(-3,3,7,7.04,-22+.48*j,-21.52+.48*j)
