"""Imagined Hardanger fiddle moot. Seven stepped pine naves, metres Y up."""
from math import cos, sin, pi
from .akita import rod
from .kigumi import block


def fork():
    """Built-up hammerpost with twin opposing oak packers under the tie tongue."""
    yield 'stem',block(-.48,.48,-2,0,-.46,.46)
    for z in (-.46,.21):
        yield 'prong',block(-.48,.48,0,.94,z,z+.25)
    for top in (False,True):
        key = block(-.48,.48,0,.24,-.21,.21)
        face = key.vertices[:,1]==(0 if top else .24)
        key.vertices[face,1] = .12+.18*key.vertices[face,0]
        yield 'oak' if top else 'birch',key
    yield 'tongue',block(-.48,.48,.24,.94,-.21,.21)


def arch(u):
    return 10-6*abs(u)-4*u*u


def strand(i,hand):
    # Two lateral waves per arch; alternate the high strand at each crossing.
    u = i/24
    return 7*u, arch(u)-.93+hand*.34*cos(2*pi*u), hand*1.45*sin(2*pi*u)


def truss(z,h):
    for s in (-1,1):
        x = 7*s
        yield 'ishi',block(x-.72,x+.72,-.6,0,z-.72,z+.72)
        yield 'mast',rod((x,0,z),(x,h-.6,z),.46)
        yield 'hammer',block(x-1.6,x+1.6,h-.6,h,z-.5,z+.5)
        yield 'knee',rod((x,h-4,z),(6*s,h-.6,z),.26)
        for role,m in fork():
            yield role,m.apply_translation([6*s,h+2,z])
        a,b = sorted((6.48*s,7.8*s))
        yield 'tie',block(a,b,h+2.24,h+2.94,z-.35,z+.35)
        # Bearing blocks at wave crossings take both strands to the roof.
        for x in (3.5,7):
            seat = h+4+arch(x/8)-.58
            foot = h+2.94 if x==7 else h+4+arch(.5)-1.42
            yield 'shoe',block(s*x-.18,s*x+.18,foot,seat,z-.22,z+.22)
            if x==3.5:
                yield 'strut',rod((6*s,h+2.94,z),(x*s,foot,z),.21)
    yield 'tie',block(-5.52,5.52,h+2.24,h+2.94,z-.35,z+.35)
    yield 'king',block(-.22,.22,h+2.94,h+13.42,z-.22,z+.22)
    for hand in (-1,1):
        def node(i):
            x,y,d = strand(i,hand)
            return x,h+4+y,z+d
        for i in range(-24,24):
            yield 'gold' if hand==1 else 'red',rod(node(i),node(i+1),.155)


def nave(n,h):
    end = 4*n+1
    for z in range(-4*n,4*n+1,4):
        yield from truss(z,h)
    for j in range(-14,15):
        i = j/2
        y = h+4+arch(i/8)
        beam = block(i-.125,i+.125,y-.58,y-.23,-end,end)
        for p in beam.vertices:
            p[1] += arch(p[0]/8)-arch(i/8)
        yield 'purlin',beam
    for i in range(-32,32):
        def course(z,w,y,t):
            m = block(i/4,(i+1)/4,h+4+y,h+4+y+t,z,w)
            for p in m.vertices:
                p[1] += arch(p[0]/8)
            return m
        for j in range(4*end):
            z = -end+j*.5
            yield 'slate' if (i//4+j//2)%4 else 'pine',course(z,z+.5,0,.11)
            if not j%4:
                yield 'rafter',course(z,z+.15,-.23,.23)
        for s in (-1,1):
            yield 'barge',course(s*end-.13,s*end+.13,-.6,.8)
    yield 'ridge',block(-.19,.19,h+14,h+14.42,-end,end)
    for s in (-1,1):
        for i in range(12):
            def scroll(j):
                return (0,h+14.2+.018*j*j,s*(end+.26*j-.013*j*j))
            yield 'gold',rod(scroll(i),scroll(i+1),.22)
        yield 'sill',block(7*s-.26,7*s+.26,0,.36,-end,end)
        for j in range(-end+1,end-1,4):
            yield 'rail',rod((7*s,h-1,j),(7*s,h-1,j+4),.23)
            yield 'brace',rod((7*s,.36,j),(7*s,h-1,j+4),.15)
    for j in range(-4*end,4*end):
        yield 'board',block(-8,8,-.16,0,j/4,(j+1)/4)
    for j in range(5):
        yield 'tread',block(-5,5,0,.25*(j+1),end-6+j,end-5+j)


def members():
    for wing in range(-3,4):
        for role,m in nave(8-abs(wing),20-4*abs(wing)):
            yield role,m.apply_translation([16*wing,0,0])
