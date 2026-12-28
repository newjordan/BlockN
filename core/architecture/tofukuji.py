"""Tōfuku-ji inspired ravine: three sky walks, six halls. Metres, Y up."""
from .garan import gallery, place
from .kigumi import block
from .shukubo import lodge
from .uto import bored


def fork(run):
    """Rake the key and all three mortises together. Heel datum y=0."""
    def rake(m):
        m.vertices[:] *= 2
        m.vertices[:,1] += .36
        m.vertices[:,0] += m.vertices[:,1]*run/6
        return m
    yield 'ray',rake(bored(-.15,.15,-.18,2.82,-.09,.09,0))
    for z in (-.155,.09):
        yield 'jaw',rake(bored(-.15,.15,-.18,.22,z,z+.065,0))
    yield 'drawkey',rake(block(-.04,.04,-.04,.04,-.24,.24))


def pier(height):
    for side in (-1,1):
        z = side*1.6
        yield 'shoe',block(-1,1,-height,1-height,z-.8,z+.8)
        yield 'pile',block(-.6,.6,1-height,-7.8,z-.46,z+.46)
        yield 'bolster',block(-2,2,-7.8,-7.1,z-.48,z+.48)
        for sign in (-1,1):
            for foot,tip in [(.42,2.4),(1.32,5.9)]:
                for role,m in fork(sign*(tip-foot)):
                    yield role,m.apply_translation([sign*foot,-7.1,z])
    yield 'crosscap',block(-.38,.38,-7.8,-7.1,-1.12,1.12)
    for i in range(3,height-8,4):
        yield 'binder',block(-.22,.22,i-height,i+.42-height,-1.14,1.14)


def crossing(height):
    for x in range(-28,29,14):
        yield from place(pier(height),x,0)
    for z in (-1.6,1.6):
        yield 'girder',block(-36,36,-1.1,-.42,z-.34,z+.34)
        for x in range(-34,34,4):
            for h in (.32,1.12):
                yield 'rail',block(x+.2,x+3.8,h,h+.14,z-.09,z+.09)
            for i in range(11):
                u = x+.4+i*.32
                yield 'spindle',block(u-.04,u+.04,.46,1.12,z-.04,z+.04)
    for x in range(-36,36):
        yield 'joist',block(x+.38,x+.62,-.42,-.22,-2,2)
    for role,m in gallery(-36,36):
        if role not in ('plaster','sill'):
            yield role,m


def members():
    yield 'stream',block(-36,36,-.45,0,-42,42)
    for j in range(3):
        h,z = 15+j*6,28*(j-1)
        for role,m in crossing(h):
            yield role,m.apply_translation([0,h,z])
        for side in (-1,1):
            for role,m in place(lodge(),49*side,z,1,.64):
                yield role,m.apply_translation([0,h,0])
            for i in range(14):
                edge = 36+(i*7%5)*.26
                yield 'ishi',block(*sorted((side*edge,side*64)),0,h-1,z-14+2*i,z-12+2*i)
            yield 'terrace',block(*sorted((36*side,64*side)),h-1,h,z-14,z+14)
            if j<2:
                for i in range(30):
                    yield 'tread',block(*sorted((36*side,38*side)),h,h+(i+1)*.2,
                                        z+2+.4*i,z+2.4+.4*i)
